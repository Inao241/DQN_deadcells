"""Self-test: checks the whole pipeline WITHOUT the game (the game, screen
capture, keyboard and HP reading are replaced by a tiny fake boss fight).

    python selftest.py

Run it once before starting real experiments. It trains every config for a
few hundred steps on your GPU, evaluates, runs both analysis scripts, and
prints PASS / FAIL. Output goes to selftest_runs/ and selftest_analysis/
(delete them afterwards).
"""
# Anaconda numpy (MKL) and PyTorch each ship libiomp5md.dll; without this the process aborts with "OMP: Error #15"
import os as _os
_os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import glob
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import types

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BOSS_MAX, PLAYER_MAX = 234930, 15482
ATTACKS = [1200, 2600, 4100]  # fake boss attacks, used to check the damage clustering


# ------------------------------------------------------------------ fake game
class FakeGame:
    def __init__(self):
        self.rng = random.Random(0)
        self.force_glitch_in = 0  # > 0: the reset that brings it to 0 always misreads (deterministic test)
        self.glitch_prob = 0.08  # set to 0 in checks that a random glitch would break
        self.reset()

    def reset(self):
        self.php, self.bhp = PLAYER_MAX, BOSS_MAX
        self.kill_pending = False
        glitch = self.rng.random() < self.glitch_prob  # boss HP misread after reset (rng always drawn: same sequence)
        if self.force_glitch_in > 0:
            self.force_glitch_in -= 1
            glitch = glitch or self.force_glitch_in == 0
        self.glitch_reads = 1 if glitch else 0

    def boss_hp(self):
        if self.glitch_reads > 0:
            return 1
        if self.php <= 1 or self.kill_pending:
            return 0  # real game: the boss pointer chain stops resolving once the player is dead
        return self.bhp

    def step(self, move, action):
        if action == 0 and self.rng.random() < 0.5:
            self.bhp -= self.rng.randint(3000, 6000)
        if self.rng.random() < 0.08:
            if not (action in (1, 2) and self.rng.random() < 0.5):
                self.php -= self.rng.choice(ATTACKS)


GAME = FakeGame()
SCREEN_LOSE_AT = set()  # grab numbers at which the fake screen capture "drops" (monitor off / screen locked)


def install_fakes():
    lib = types.ModuleType("lib")

    GetScreen = types.ModuleType("lib.GetScreen")
    class _Screen:
        def __init__(self):
            self.n_lost, self.on_lost, self.grabs = 0, None, 0
        def grab(self):
            self.grabs += 1
            if self.grabs in SCREEN_LOSE_AT:  # like lib/GetScreen.py after it recovered from an outage
                self.n_lost += 1
                if self.on_lost:
                    self.on_lost()
            # like ToTensor on the uint8 screenshot: values are k/255
            return torch.randint(0, 256, (4, 128, 128), device=DEVICE).float().div(255)
    GetScreen.GetScreen = _Screen

    Actions = types.ModuleType("lib.Actions")
    for n in ("Nothing", "Move_Left", "Move_Right", "Attack", "Jump", "Roll", "Shield"):
        setattr(Actions, n, lambda: None)

    GetHp = types.ModuleType("lib.GetHp")
    class _Hp:
        def get_self_hp(self):
            if GAME.kill_pending:  # real game: a dead player reads 1 HP, not 0
                GAME.kill_pending, GAME.php = False, 1
            return GAME.php
        def get_boss_hp(self):
            return GAME.boss_hp()
        def set_self_hp(self, v):
            GAME.php, GAME.kill_pending = v, True
        def set_boss_hp(self, v):
            GAME.bhp = v
    GetHp.Hp_getter = _Hp

    env = types.ModuleType("lib.env")
    class _Env:
        def _reset(self):
            GAME.reset()
        def step(self, move, action, pre_p, pre_b):
            GAME.step(move, action)
            p, b = GAME.php, GAME.boss_hp()
            if GAME.glitch_reads > 0:  # the misread lasts for exactly one step
                GAME.glitch_reads -= 1
            if p > 1 and b <= 1:
                return 100, True, p, b, 0, 0
            if p <= 1:
                return -10, True, p, b, 0, 0
            r = 3 * min((pre_b - b) / 2000, 1) - 5 * min((pre_p - p) / 1000, 1) - 0.01
            return max(min(r, 5), -5), False, p, b, pre_p - p, pre_b - b
    env.env = _Env

    import importlib.util  # the real lib/timing.py (game-speed scaling of the waits) is used as is
    spec = importlib.util.spec_from_file_location("lib.timing", os.path.join(HERE, "lib", "timing.py"))
    timing = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(timing)

    for name, mod in (("GetScreen", GetScreen), ("Actions", Actions), ("GetHp", GetHp), ("env", env),
                      ("timing", timing)):
        setattr(lib, name, mod)
        sys.modules["lib." + name] = mod
    sys.modules["lib"] = lib

    kb = types.ModuleType("keyboard")
    kb.is_pressed = lambda k: False
    sys.modules["keyboard"] = kb
    pg = types.ModuleType("pygetwindow")
    pg.getWindowsWithTitle = lambda t: [types.SimpleNamespace(size=None, title="Dead Cells")]
    sys.modules["pygetwindow"] = pg
    sh = types.ModuleType("speedhack")
    sh.calls = []
    sh.set_speed = lambda v, pid=None: sh.calls.append(v)
    sys.modules["speedhack"] = sh
    time.sleep = lambda s: None  # the real reset sequence sleeps ~20 s


# ------------------------------------------------------------------ checks
FAILS = []


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def raises(f):
    try:
        f()
    except RuntimeError:
        return True
    return False


def check_real_getscreen():
    """lib/GetScreen.py itself, with fake dxcam / win32gui: recovery after an outage, give-up timeout."""
    import importlib.util
    print("\n[3c] lib/GetScreen.py recovers from a lost screen capture (fake dxcam 0.0.5)")
    plan = dict(grabs=0, lose_at=set(), create_fail=0, none_forever=False)
    dx = types.ModuleType("dxcam")

    class Singleton(type):
        _instances = {}
        def __call__(cls, *a, **k):
            if cls not in cls._instances:
                cls._instances[cls] = super().__call__(*a, **k)
            return cls._instances[cls]

    class FakeCam:
        def grab(self, region):
            plan["grabs"] += 1
            if plan["grabs"] in plan["lose_at"]:
                self._on_output_change()  # dxcam 0.0.5 calls this on DXGI_ERROR_ACCESS_LOST
                return None
            if plan["none_forever"]:
                return None
            return np.random.randint(0, 255, (540, 960, 3), dtype=np.uint8)
        def _on_output_change(self):
            raise AssertionError("dxcam's own busy-retry loop was not replaced")
        def release(self):
            pass

    class DXFactory(metaclass=Singleton):
        _camera_instances = {}
        def __init__(self):
            dx.n_factories += 1
        def create(self):
            if plan["create_fail"] > 0:
                plan["create_fail"] -= 1
                raise OSError("DuplicateOutput failed (monitor still off)")
            self._camera_instances[0] = cam = FakeCam()
            return cam

    dx.n_factories = 0
    dx.Singleton = Singleton
    setattr(dx, "__factory", DXFactory())
    dx.create = lambda: getattr(dx, "__factory").create()
    w32 = types.ModuleType("win32gui")
    w32.FindWindow = lambda cls, title: 1
    w32.GetWindowRect = lambda h: (0, 0, 960, 540)
    w32.MoveWindow = lambda *a: None

    saved = {k: sys.modules.get(k) for k in ("dxcam", "win32gui")}
    sys.modules.update(dxcam=dx, win32gui=w32)
    try:
        spec = importlib.util.spec_from_file_location("real_GetScreen", os.path.join(HERE, "lib", "GetScreen.py"))
        GS = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(GS)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    GS.RETRY_EVERY_S = 0.0
    GS.NO_FRAME_TIMEOUT_S = 0.05

    released = []
    sc = GS.GetScreen(recover_timeout_s=5)
    sc.on_lost = lambda: released.append(1)
    x = sc.grab()
    check(tuple(x.shape) == (4, 128, 128) and sc.n_lost == 0, "normal grab -> (4, 128, 128)")
    plan.update(lose_at={plan["grabs"] + 2}, create_fail=3)
    x = sc.grab()
    check(tuple(x.shape) == (4, 128, 128) and sc.n_lost == 1 and released == [1] and dx.n_factories >= 4,
          "access lost -> keys released, camera + monitor list rebuilt until it works, n_lost = 1")
    plan.update(none_forever=True)
    sc.recover_timeout_s = 0.3
    check(raises(sc.grab), "no frames at all -> RuntimeError after the recovery timeout (run stops cleanly)")


def check_time_scale(C, root):
    print("\n[3h] game speed: game-time waits scale by 2/speed (2x = old timing); loading waits are real time")
    import importlib.util
    timing = sys.modules["lib.timing"]
    calls = []
    saved_sleep, saved_sk = time.sleep, sys.modules.get("lib.SendKey")
    time.sleep = lambda s: calls.append(round(s, 6))
    sk = types.ModuleType("lib.SendKey")
    sk.PressKey = sk.ReleaseKey = lambda k: None
    sys.modules["lib.SendKey"] = sk

    def load(name, fn):  # the REAL lib/Actions.py / lib/env.py, with fake key presses and HP
        spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, "lib", fn))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m

    def sleeps(f):
        calls.clear()
        f()
        return list(calls)
    try:
        A = load("selftest_real_Actions", "Actions.py")
        E = load("selftest_real_env", "env.py").env()
        acts = lambda: [sleeps(A.Attack), sleeps(A.Shield), sleeps(A.Roll), sleeps(A.Jump),
                        sleeps(A.Nothing_action), sleeps(A.Move_Left), sleeps(A.Move_Right), sleeps(A.Nothing)]
        old_acts = [[0.05]] * 5 + [[0.01], [0.01], []]
        old_reset = [8, 0.1, 0.5, 0.1, 5, 4]
        GAME.reset()  # boss alive: the boss HP can be read right after the walk
        timing.set_game_speed(2.0)
        check(acts() == old_acts and sleeps(E._reset) == old_reset and E.last_walk_extra_s == 0,
              "2x: key holds and reset waits are exactly the old ones (%s)" % old_reset)
        timing.set_game_speed(0)
        check(timing.SCALE == 1.0 and acts() == old_acts, "speed 0 (leave the speed alone) keeps the 2x timing")
        timing.set_game_speed(5.0)
        check(acts() == [[0.02]] * 5 + [[0.004], [0.004], []], "5x: key holds x0.4 (same game time)")
        r5 = sleeps(E._reset)
        check(r5 == [8, 0.04, 0.2, 0.04, 5, 1.6],
              "5x: death screen and level load stay real seconds, R presses / walking x0.4 (%s)" % r5)
        timing.set_game_speed(1.0)
        check(sleeps(E._reset) == [8, 0.2, 1.0, 0.2, 5, 8], "1x (human baseline): R presses / walking x2")
        # 3x: shorter measured waits; the load wait follows the boss HP
        timing.set_game_speed(3.0)
        walk3 = [0.066667, 0.333333, 0.066667]
        r3 = sleeps(E._reset)
        check(r3 == [timing.FAST_DEATH_WAIT_S] + walk3 + [0.5, 2.666667] and E.last_walk_extra_s == 0,
              "3x: death wait %.1f s, 0.5 s after the boss HP shows, same walk in game time (%s)" % (timing.FAST_DEATH_WAIT_S, r3))
        real_hp = E.hp_getter
        seq3 = iter([0] * 6)
        E.hp_getter = types.SimpleNamespace(get_boss_hp=lambda: next(seq3, 230000), get_self_hp=lambda: PLAYER_MAX)
        r = sleeps(E._reset)
        check(r == [timing.FAST_DEATH_WAIT_S] + walk3 + [timing.WALK_POLL_S] * 6 + [0.5, 2.666667],
              "3x slow load: waits for the boss HP (6 polls), then the margin and the walk")
        E.hp_getter = types.SimpleNamespace(get_boss_hp=lambda: 0, get_self_hp=lambda: PLAYER_MAX)
        r = sleeps(E._reset)
        n3 = r.count(timing.WALK_POLL_S)
        check(E.door_missed and 0.5 not in r and 2.666667 not in r
              and abs(n3 * timing.WALK_POLL_S - timing.FAST_LOAD_TIMEOUT_S) < 2 * timing.WALK_POLL_S,
              "3x, boss HP never shows: gives up after the load timeout and does not walk past the door")
        # recovery: R again without walking, a small step right from the 2nd retry on, never left
        keys, g = [], E._reset.__globals__
        saved_g = g["PressKey"], g["Actions"]
        g["PressKey"] = lambda k: keys.append("R" if k == g["R"] else k)
        g["Actions"] = types.SimpleNamespace(Nothing=lambda: None, Move_Right=lambda: keys.append("right"),
                                             Move_Left=lambda: keys.append("left"))
        r = sleeps(lambda: E.retry_door(step_right=False))
        check(keys == ["R"] and E.door_missed and 2.666667 not in r,
              "3x retry: R where the player stands, no walk while the level is not loaded")
        keys.clear()
        r = sleeps(lambda: E.retry_door(step_right=True))
        check(keys == ["right", "R"] and r[0] == 0.2 and E.door_missed, "3x 2nd retry: a small step right, then R")
        keys.clear()
        E.hp_getter = types.SimpleNamespace(get_boss_hp=lambda: 230000, get_self_hp=lambda: PLAYER_MAX)
        r = sleeps(lambda: E.retry_door(step_right=False))
        check(keys == ["R", "right"] and not E.door_missed and r[-2:] == [0.5, 2.666667],
              "3x retry that loads the level: margin, then the walk in")
        g["PressKey"], g["Actions"] = saved_g
        E.hp_getter = real_hp
        # slow load: the boss HP shows up only after 6 more polls -> keep walking until then
        timing.set_game_speed(5.0)
        real_hp = E.hp_getter
        seq = iter([0] * 6)
        E.hp_getter = types.SimpleNamespace(get_boss_hp=lambda: next(seq, 230000), get_self_hp=lambda: PLAYER_MAX)
        r = sleeps(E._reset)
        check(r[:6] == [8, 0.04, 0.2, 0.04, 5, 1.6] and r[6:] == [timing.WALK_POLL_S] * 6
              and abs(E.last_walk_extra_s - 6 * timing.WALK_POLL_S) < 1e-9,
              "slow load: keeps walking right until the boss HP can be read (6 polls)")
        E.hp_getter = types.SimpleNamespace(get_boss_hp=lambda: 0, get_self_hp=lambda: PLAYER_MAX)
        r = sleeps(E._reset)
        n = len(r) - 6
        check(abs(n * timing.WALK_POLL_S - timing.WALK_EXTRA_MAX_S) < timing.WALK_POLL_S + 1e-9,
              "never in the boss room: the extra walk stops after WALK_EXTRA_MAX_S (%d polls)" % n)
        E.hp_getter = real_hp
        s = C.GameSession(resize_window=False, game_speed=5.0)
        check(abs(s.time_scale - 0.4) < 1e-9 and abs(timing.SCALE - 0.4) < 1e-9,
              "GameSession(game_speed=5) sets the scale to 0.4")
        calls.clear()
        s.force_end_episode()
        check(calls and calls[-1] == 0.4, "force_end_episode waits 1 s of 2x-time after the death (0.4 s at 5x)")
        GAME.reset()
        s2 = C.GameSession(resize_window=False, game_speed=2.0)
        s2.reset()
        check(s2.time_scale == 1.0 and s2.n_resets == 1 and s2.n_reset_recoveries == 0,
              "GameSession counts resets and recovery walks (2x -> scale 1)")
    finally:
        timing.set_game_speed(2.0)
        time.sleep = saved_sleep
        if saved_sk is None:
            sys.modules.pop("lib.SendKey", None)
        else:
            sys.modules["lib.SendKey"] = saved_sk
    sm = json.load(open(os.path.join(root, "dqn", "seed0", "summary.json")))
    check(sm.get("resets", 0) > 0 and sm.get("reset_recoveries") == 0 and sm.get("mean_reset_s") is not None
          and sm.get("walk_extended") == 0 and sm.get("walk_extra_s") == 0,
          "summary.json records resets, mean reset time, recovery walks and extended walks")
    s3 = C.GameSession(resize_window=False, game_speed=5.0)
    s3.env.last_walk_extra_s = 0.3
    s3._count_walk()
    check(s3.n_walk_extended == 1 and abs(s3.walk_extra_s - 0.3) < 1e-9, "GameSession counts extended walks")
    # recovery: never a left key; door_missed wins even if the boss HP reads fine (a load later than the timeout)
    retries, lefts = [], []
    s3.Actions.Move_Left, real_left = lambda: lefts.append(1), s3.Actions.Move_Left

    def fake_env(misses):
        e = types.SimpleNamespace(door_missed=False, last_walk_extra_s=0.0)
        def reset_():
            e.door_missed = len(retries) < misses
        def retry(step_right):
            retries.append(step_right)
            e.door_missed = len(retries) < misses
        e._reset, e.retry_door = reset_, retry
        return e
    GAME.reset()
    s3.env = fake_env(2)
    s3.reset()
    check(retries == [False, True] and s3.n_reset_recoveries == 2 and not lefts,
          "recovery: R retries, a step right from the 2nd on, no walking left, even with the boss HP readable")
    retries.clear()
    s3.env = fake_env(9)
    check(raises(s3.reset) and len(retries) == 3 and not lefts, "recovery gives up after 3 retries (run stops cleanly)")
    s3.Actions.Move_Left = real_left
    timing.set_game_speed(2.0)
    # one runs/ folder = one game speed
    d = os.path.join(root, "_speed", "dqn", "seed0")
    os.makedirs(d, exist_ok=True)
    json.dump({"game_speed": 2.0}, open(os.path.join(d, "config.json"), "w"))
    rx = [sys.executable, os.path.join(HERE, "run_experiments.py"), "--runs-root", os.path.join(root, "_speed"),
          "--configs", "dqn", "--seeds", "0", "--random-baseline", "0"]
    envx = dict(os.environ, DQN_ALLOW_ANY_ENV="1")
    out = subprocess.run(rx + ["--plan", "--game-speed", "5"], capture_output=True, text=True, env=envx).stdout
    check("WARNING: not 5x" in out, "run_experiments --plan warns about runs at another game speed")
    code = subprocess.run(rx + ["--game-speed", "5"], capture_output=True, text=True, env=envx).returncode
    check(code == 6, "run_experiments stops (exit 6) when runs/ holds runs at another game speed (got %s)" % code)
    pr = subprocess.run([sys.executable, os.path.join(HERE, "pilot_report.py"), os.path.join(root, "dqn", "seed0"),
                         os.path.join(root, "dqn", "seed0")], capture_output=True, text=True)
    check(pr.returncode == 0 and "per GAME minute" in pr.stdout and " vs " in pr.stdout,
          "pilot_report.py runs on a finished run")


def check_race_reward(C):
    print("\n[3g] race reward: 100 x (boss HP fraction lost - lambda x player HP fraction lost)")
    rr, P, B = C.race_reward, PLAYER_MAX, 230000
    r, m = rr(P, P - 1000, B, B - 1000, P, B, False, False)
    check(abs(r - 100 * (1000 / B - 1000 / P)) < 1e-9 and not m, "one step: %.3f" % r)
    r, m = rr(P, P - 1000, B, B, P, B, False, False, lam=2.0)
    check(abs(r + 200 * 1000 / P) < 1e-9, "lambda weights the player's HP")
    r, m = rr(P, P, B, B - 0.2 * B, P, B, False, False)
    check(r == 0 and m, "a boss HP jump > 5% in one step is a misread: reward 0")
    r, m = rr(P, P - 0.5 * P, B, B, P, B, False, False)
    check(r == 0 and m, "a player HP jump > 30% in one step is a misread: reward 0")
    r, m = rr(1000, 1, 50000, 50000, P, B, True, False)
    check(abs(r + 100 * 1000 / P) < 1e-9 and not m, "death: all HP that was left is lost (a dead player reads 1)")
    r, m = rr(9000, 9000, 2000, 0, P, B, False, True, win_bonus=20.0)
    check(abs(r - (100 * 2000 / B + 20)) < 1e-9, "win: the last boss HP + win bonus")
    legacy = {k: None for k in C.RESUME_KEYS if not k.startswith("reward")}
    race = dict(legacy, reward="race", reward_lambda=1.0, reward_win_bonus=0.0)
    check(C.resume_diff(race, dict(race)) == [] and C.resume_diff(race, dict(race, reward_lambda=2.0)) == ["reward_lambda"],
          "resume needs the same reward settings")
    check("reward" in C.resume_diff(legacy, dict(legacy, reward="race", reward_lambda=1.0, reward_win_bonus=0.0))
          and C.resume_diff(legacy, dict(legacy, reward="orig", reward_lambda=1.0, reward_win_bonus=0.0)) == [],
          "a run saved before the reward keys counts as reward orig (never resumed as race)")
    # whole episodes with the fake game: the return telescopes to 100 * [(1 - b_T) - (1 - p_T)]
    for mode in ("race", "orig"):
        sess = C.GameSession(resize_window=False, game_speed=None, reward=mode)
        bad, n, outs = [], 0, set()
        for _ in range(40):
            sess.reset()
            if sess.boss_max_hp <= 1:  # boss HP misread at reset (the fake game does this on purpose)
                continue
            total, steps, raw = 0.0, 0, []
            while True:
                res = sess.step(random.randint(0, 2), random.randint(0, 4))
                total += res.reward
                steps += 1
                if res.done or steps >= 3000:
                    break
            if not res.done or C.is_glitch_win(res, steps - 1):
                continue
            n += 1
            outs.add("win" if res.win else "loss")
            if mode == "race":
                b_T = 0.0 if res.win else res.new_boss_hp / sess.boss_max_hp
                p_T = res.new_player_hp / sess.player_max_hp if res.win else 0.0
                want = 100 * ((1 - b_T) - (1 - p_T))
                if abs(total - want) > 1e-6:
                    bad.append((total, want))
        if mode == "race":
            check(n >= 10 and not bad and sess.n_reward_misreads == 0,
                  "race: %d fake episodes (%s), return = 100 x [(1 - boss left) - (1 - player left)] (%d off)"
                  % (n, "/".join(sorted(outs)), len(bad)))
        else:
            check(n >= 10 and sess.reward_mode == "orig", "orig mode still runs (%d fake episodes)" % n)
    try:
        C.GameSession(resize_window=False, game_speed=None, reward="nope")
        refused = False
    except ValueError:
        refused = True
    check(refused, "unknown reward is refused")


def check_enrage(C, train_ablation, evaluate, root):
    print("\n[3i] enrage curriculum: some training episodes start with the boss HP written down to 31%")
    d = os.path.join(root, "enrage", "seed0")
    code = train_ablation.main(["--run-dir", d, "--max-steps", "1500", "--batch-size", "32", "--capacity", "1500",
                                "--max-episode-steps", "400", "--no-resize-window", "--device", DEVICE,
                                "--max-glitches", "1000", "--seed", "2", "--best-window", "2",
                                "--enrage-start-prob", "0.5", "--enrage-start-frac", "0.31"], check_keys=lambda: False)
    rows = read_rows(os.path.join(d, "episodes.csv"))
    enr = [r for r in rows if float(r["boss_start_frac"]) < 0.999]
    full = [r for r in rows if float(r["boss_start_frac"]) >= 0.999]
    check(code == 0 and enr and full, "training mixes enrage starts (%d) and full fights (%d)" % (len(enr), len(full)))
    check(all(abs(float(r["boss_start_frac"]) - 0.31) < 0.02 and int(r["boss_hp_max"]) == BOSS_MAX for r in enr),
          "enrage starts begin at 31% and keep the real boss max HP (net input and reward stay correct)")
    bad = [r for r in enr if r["outcome"] == "loss" and abs(
        float(r["return"]) - 100 * ((float(r["boss_start_frac"]) - float(r["boss_hp_frac_end"])) - 1)) > 1e-2]
    n_loss = sum(r["outcome"] == "loss" for r in enr)
    check(n_loss > 0 and not bad, "race return of an enrage-start loss = 100 x [(start - boss left) - 1] (%d losses, %d off)"
          % (n_loss, len(bad)))
    cfg = json.load(open(os.path.join(d, "config.json")))
    check(cfg["enrage_start_prob"] == 0.5 and cfg["enrage_start_frac"] == 0.31, "curriculum settings in config.json")
    plain = read_rows(os.path.join(root, "dqn", "seed0", "episodes.csv"))
    check(all(float(r["boss_start_frac"]) == 1.0 for r in plain)
          and json.load(open(os.path.join(root, "dqn", "seed0", "config.json")))["enrage_start_prob"] == 0.0,
          "off by default: every episode is a full fight")
    if os.path.exists(os.path.join(d, "best.pt")):
        meta = torch.load(os.path.join(d, "best.pt"), map_location="cpu").get("extra", {})
        full_eps = {int(r["episode"]) for r in full}
        check(meta.get("episode") in full_eps, "best.pt is chosen on full fights only (saved after episode %s)"
              % meta.get("episode"))
    code = evaluate.main(["--run-dir", d, "--episodes", "3", "--no-resize-window", "--device", DEVICE],
                         check_keys=lambda: False)
    ev = read_rows(os.path.join(d, "eval.csv"))
    check(code == 0 and len(ev) >= 3 and all(float(r["boss_start_frac"]) == 1.0 for r in ev),
          "eval always plays full fights")
    out = subprocess.run([sys.executable, os.path.join(HERE, "check_progress.py"), d, "--group", "5"],
                         capture_output=True, text=True)
    check(out.returncode == 0 and "enrage-start episodes" in out.stdout and "full fights only" in out.stdout,
          "check_progress.py shows enrage starts and full fights separately")
    # the write does not take (e.g. a wrong pointer): the episode stays a full fight
    sess = C.GameSession(resize_window=False, game_speed=None)
    for _ in range(10):
        sess.reset()
        if sess.boss_max_hp > 1:
            break
    orig = sess.hp.set_boss_hp
    sess.hp.set_boss_hp = lambda v: None
    ok = sess.start_from_boss_frac(0.31, rereads=2)
    sess.hp.set_boss_hp = orig
    check(not ok and sess.boss_start_frac == 1.0, "a boss HP write that does not take leaves a full fight")
    ok = sess.start_from_boss_frac(0.31)
    check(ok and abs(sess.boss_frac - 0.31) < 0.01, "start_from_boss_frac: boss at 31%%, max HP unchanged (%d)"
          % sess.boss_max_hp)
    legacy = {k: None for k in C.RESUME_KEYS if not k.startswith(("reward", "enrage"))}
    new = dict(legacy, reward="orig", reward_lambda=1.0, reward_win_bonus=0.0, enrage_start_prob=0.0,
               enrage_start_frac=0.31)
    check(C.resume_diff(legacy, new) == [] and C.resume_diff(legacy, dict(new, enrage_start_prob=0.5)) == ["enrage_start_prob"],
          "an old run counts as curriculum off; turning it on is a new setting (no resume)")


def read_rows(path):
    import csv as _csv
    with open(path, newline="") as f:
        return list(_csv.DictReader(f))


def check_snapshots(C, train_ablation, evaluate, root):
    print("\n[3s] policy snapshots every N steps survive q / rollback and can be evaluated")
    d = os.path.join(root, "snapshots", "seed0")
    args = ["--run-dir", d, "--seed", "3", "--max-steps", "900", "--snapshot-every", "200", "--snapshot-from", "200",
            "--batch-size", "32", "--capacity", "300", "--max-episode-steps", "120", "--no-resize-window",
            "--device", DEVICE, "--max-glitches", "1000", "--resume-every", "2"]

    def quit_after(k):
        n = [0]

        def f():
            n[0] += 1
            return n[0] >= k
        return f

    def saved():
        return {k: torch.load(p, map_location="cpu", weights_only=False)["extra"]["global_step"]
                for k, p in C.list_snapshots(d)}
    train_ablation.main(args, check_keys=quit_after(230))  # q at step 229
    early = os.path.join(root, "_snap_resume.pt")
    shutil.copy(os.path.join(d, "resume.pt"), early)
    train_ablation.main(args, check_keys=quit_after(300))  # continues to ~529
    before = saved()
    check(400 in before and all(s >= k for k, s in before.items()), "snapshots written while training (%s)" % before)
    shutil.copy(early, os.path.join(d, "resume.pt"))  # as if killed: back to step 229
    code = train_ablation.main(args, check_keys=lambda: False)
    after = saved()
    check(code == 0 and sorted(after) == [200, 400, 600, 800] and all(k <= s < k + 200 for k, s in after.items()),
          "after a rollback to step 229 and the finish: one snapshot per 200 steps from 200, none >= max steps (%s)"
          % after)
    check(all(s != before[k] for k, s in after.items() if k in before and before[k] > 229),
          "snapshots saved after the resume point were replaced by the new trajectory's")
    sz = os.path.getsize(C.snapshot_path(d, 400)) / os.path.getsize(os.path.join(d, "final.pt"))
    check(sz < 0.5, "a snapshot is the online nets only (%.0f%% of final.pt)" % (100 * sz))
    code = evaluate.main(["--run-dir", d, "--checkpoint", os.path.relpath(C.snapshot_path(d, 400), d),
                          "--tag", C.snapshot_tag(400), "--episodes", "2", "--no-resize-window", "--device", DEVICE],
                         check_keys=lambda: False)
    ev = read_rows(os.path.join(d, "eval_s400.csv"))
    check(code == 0 and len(ev) >= 2 and os.path.exists(os.path.join(d, "EVAL_S400_DONE"))
          and ev[0]["checkpoint"].replace("\\", "/") == "snapshots/step_400.pt",
          "evaluate.py runs a snapshot (eval_s400.csv, EVAL_S400_DONE, %d episodes)" % len(ev))
    check(C.snapshot_tag(110000) == "s110k" and C.list_snapshots(os.path.join(root, "nope")) == []
          and C.parse_step_label("110k") == 110000, "snapshot names: step_110k.pt / tag s110k")


def check_prepare_extension(C, train_ablation, evaluate, root):
    print("\n[3t] prepare_extension.py: copy finished runs to a new root, the queue's trainer continues them")
    import prepare_extension as PX
    src_root, dst_root = os.path.join(root, "px_src"), os.path.join(root, "px_dst")
    extra = ("--batch-size 32 --capacity 300 --max-episode-steps 120 --no-resize-window --device %s "
             "--max-glitches 1000 --keep-resume --snapshot-every 100 --snapshot-from 300" % DEVICE)
    run_args = lambda d, steps: ["--run-dir", d, "--double", "1", "--per", "0", "--dueling", "0", "--seed", "0",
                                 "--max-steps", str(steps), "--game-speed", "2", "--expect-player-hp", "0"] + extra.split()
    src = os.path.join(src_root, "double", "seed0")
    train_ablation.main(run_args(src, 400), check_keys=lambda: False)
    evaluate.main(["--run-dir", src, "--episodes", "2", "--no-resize-window", "--device", DEVICE], check_keys=lambda: False)
    before = sorted(os.listdir(src))
    px = ["--src", src_root, "--dst", dst_root, "--from-steps", "400", "--game-speed", "2", "--expect-player-hp", "0",
          "--extra=" + extra]
    check(PX.main(px + ["--extra=" + extra.replace("--capacity 300", "--capacity 301")]) == 1
          and not os.path.exists(dst_root), "a run whose settings differ from the queue's stops the copy (nothing copied)")
    check(PX.main(px) == 0, "copied")
    dst = os.path.join(dst_root, "double", "seed0")
    names = set(os.listdir(dst))
    check(sorted(os.listdir(src)) == before, "the source run is not changed")
    check({"DONE_400", "summary_400.json", "final_400.pt", "config_400.json", "eval_400", "COPY_OK"} <= names
          and not {"DONE", "final.pt", "eval.csv", "EVAL_DONE"} & names,
          "the 400-step results are set aside (DONE_400, final_400.pt, eval_400/)")
    check(os.path.exists(C.snapshot_path(dst, 400)) and "EVAL_S400_DONE" in names and "eval_s400.csv" in names,
          "the old final.pt is the 400-step snapshot, its eval is that snapshot's eval")
    check(PX.main(px) == 0, "running it again skips the copied run")
    code = train_ablation.main(run_args(dst, 700), check_keys=lambda: False)
    cfg = json.load(open(os.path.join(dst, "config.json")))
    ep = read_rows(os.path.join(dst, "episodes.csv"))
    snaps = [k for k, _ in C.list_snapshots(dst)]
    check(code == 0 and len(cfg["resumes"]) == 1 and int(ep[-1]["global_step"]) >= 700
          and [int(r["episode"]) for r in ep] == list(range(len(ep))),
          "the trainer resumed from resume.pt (not a fresh start) and reached 700 steps (%d episodes)" % len(ep))
    check(snaps == [300, 400, 500, 600], "snapshots 300 (from the first part), 400 (= old final.pt), 500, 600 (%s)" % snaps)


def check_resume(C, train_ablation, root):
    print("\n[3e] training quit with q (or killed) continues where it stopped")
    import csv as _csv
    game_rng = GAME.rng.getstate()  # put the fake game's RNG back afterwards: later checks expect its sequence

    def rows(p):
        if not os.path.exists(p):
            return []
        with open(p, newline="") as f:
            return list(_csv.DictReader(f))

    # exact round trips: replay buffer, learner, RNG
    buf = C.ReplayBuffer(50, True, 0.6, 0.01, DEVICE)
    fr = [torch.randint(0, 256, (4, 128, 128), device=DEVICE).float().div(255) for _ in range(31)]
    for i in range(30):
        buf.append(C.Experience(fr[i], i % 3, i % 5, 0.1 * i, i % 7 == 0, fr[i + 1], .5, .4, .9, .8))
    buf.update_priorities("move", np.arange(10), np.linspace(0.1, 3, 10))
    buf.update_priorities("action", np.arange(5), np.full(5, 2.0))
    os.makedirs(root, exist_ok=True)
    p = os.path.join(root, "_buffer.pt")
    torch.save(C.buffer_state(buf), p)
    buf2 = C.ReplayBuffer(50, True, 0.6, 0.01, DEVICE)
    C.restore_buffer(buf2, torch.load(p, map_location="cpu", weights_only=False))
    same = all(torch.equal(a.state, b.state) and torch.equal(a.new_state, b.new_state)
               and tuple(a[1:5]) == tuple(b[1:5]) and tuple(a[6:]) == tuple(b[6:]) for a, b in zip(buf.buffer, buf2.buffer))
    shared = all(buf2.buffer[i].new_state is buf2.buffer[i + 1].state for i in range(29))
    check(len(buf2) == 30 and same and shared and list(buf.prio["move"]) == list(buf2.prio["move"])
          and list(buf.prio["action"]) == list(buf2.prio["action"]) and buf.max_td == buf2.max_td,
          "replay buffer save/restore is exact (frames, shared next states, PER priorities)")
    check(os.path.getsize(p) < 31 * 4 * 128 * 128 * 1.2,
          "each state stored once as uint8 (%d KB for 30 transitions)" % (os.path.getsize(p) // 1024))
    cfg = dict(dueling=1, double=1, lr=1e-3, gamma=0.9, batch_size=8, tau=0.5)
    L1 = C.Learner(cfg, DEVICE)
    for _ in range(3):
        L1.optimize(buf, 0.5)
    torch.save(L1.full_state(), p)
    L2 = C.Learner(cfg, DEVICE)
    L2.load_full_state(torch.load(p, map_location="cpu", weights_only=False))
    st = C.buffer_state(buf)  # one identical buffer each: optimize() changes the PER priorities
    for L in (L1, L2):
        b = C.ReplayBuffer(50, True, 0.6, 0.01, DEVICE)
        C.restore_buffer(b, st)
        np.random.seed(5)
        torch.manual_seed(5)
        L.optimize(b, 0.5)
    same = all(torch.allclose(a, b, atol=1e-6) for a, b in zip(
        list(L1.action_net.parameters()) + list(L1.move_tgt.parameters()),
        list(L2.action_net.parameters()) + list(L2.move_tgt.parameters())))
    check(same and L1.updates == L2.updates == 4, "learner save/restore (nets, target nets, Adam) continues identically")
    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    torch.save(C.rng_state(), p)
    a = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    C.set_rng_state(torch.load(p, map_location="cpu", weights_only=False))
    check(a == (random.random(), float(np.random.rand()), float(torch.rand(1))), "RNG states save/restore")

    def quit_after(k):
        n = [0]

        def f():
            n[0] += 1
            return n[0] >= k
        return f

    # q -> continue; then a "killed" process: logs go past the resume.pt that is used
    d = os.path.join(root, "resume", "seed0")
    args = ["--run-dir", d, "--double", "1", "--per", "1", "--dueling", "1", "--seed", "2", "--max-steps", "700",
            "--batch-size", "32", "--capacity", "300", "--max-episode-steps", "120", "--no-resize-window",
            "--device", DEVICE, "--max-glitches", "1000", "--damage-frame-prob", "1", "--resume-every", "3"]
    code1 = train_ablation.main(args, check_keys=quit_after(230))
    info = json.load(open(os.path.join(d, "resume.json")))
    ep1, dm1 = rows(os.path.join(d, "episodes.csv")), rows(os.path.join(d, "damage_events.csv"))
    n_cut = sum(int(r["episode"]) >= info["episode"] for r in dm1)
    check(code1 == 2 and os.path.exists(os.path.join(d, "resume.pt")) and not os.path.exists(os.path.join(d, "DONE"))
          and info["episode"] == len(ep1) and info["global_step"] == 229 and info["replay_buffer"] > 0,
          "q saves resume.pt (episode %d, step %d, %d hits in the cut-off episode)" % (
              info["episode"], info["global_step"], n_cut))
    shutil.copy(os.path.join(d, "resume.pt"), os.path.join(root, "_resume_snapshot.pt"))
    code2 = train_ablation.main(args, check_keys=quit_after(200))
    ep2 = rows(os.path.join(d, "episodes.csv"))
    check(code2 == 2 and len(ep2) > len(ep1) and json.load(open(os.path.join(d, "config.json")))["resumes"][0]["global_step"] == 229,
          "the re-run continued from step 229 and was quit again at episode %d" % len(ep2))
    # as if the second attempt had been killed: only the first resume.pt survived
    shutil.copy(os.path.join(root, "_resume_snapshot.pt"), os.path.join(d, "resume.pt"))
    code3 = train_ablation.main(args, check_keys=lambda: False)
    ep, dm = rows(os.path.join(d, "episodes.csv")), rows(os.path.join(d, "damage_events.csv"))
    cfg3 = json.load(open(os.path.join(d, "config.json")))
    summ = json.load(open(os.path.join(d, "summary.json")))
    gs = [int(r["global_step"]) for r in ep]
    gd = [int(r["global_step"]) for r in dm]
    check(code3 == 0 and os.path.exists(os.path.join(d, "DONE")) and [int(r["episode"]) for r in ep] == list(range(len(ep)))
          and all(x < y for x, y in zip(gs, gs[1:])) and gs[-1] >= 700 and summ["global_step"] == gs[-1]
          and len(cfg3["resumes"]) == 1 and summ["resumes"] == 1 and not os.path.exists(os.path.join(d, "resume.pt")),
          "rolled back to the saved state and finished: episodes 0..%d in order, steps increasing, resume.pt removed"
          % (len(ep) - 1))
    unfinished = os.path.join(d, "damage_frames", "_unfinished_episodes")
    n_moved = len(os.listdir(unfinished)) if os.path.isdir(unfinished) else 0
    check(all(x <= y for x, y in zip(gd, gd[1:])) and all(r["frames"] and os.path.exists(
        os.path.join(d, "damage_frames", r["frames"])) for r in dm) and n_moved >= n_cut,
          "hits of cut-off / rolled-back episodes are dropped, their frames moved aside (%d)" % n_moved)

    d = os.path.join(root, "resume_changed", "seed0")
    args = ["--run-dir", d, "--max-steps", "150", "--batch-size", "16", "--capacity", "200", "--max-episode-steps",
            "120", "--no-resize-window", "--device", DEVICE, "--max-glitches", "1000"]
    train_ablation.main(args, check_keys=quit_after(60))
    code = train_ablation.main(args + ["--lr", "0.001"], check_keys=lambda: False)
    moved = [x for x in os.listdir(os.path.dirname(d)) if "_incomplete_" in x]
    check(code == 0 and len(moved) == 1 and json.load(open(os.path.join(d, "config.json")))["resumes"] == [],
          "different hyperparameters (lr) start over instead of resuming")
    d = os.path.join(root, "resume_fresh", "seed0")
    args = ["--run-dir", d, "--max-steps", "150", "--batch-size", "16", "--capacity", "200", "--max-episode-steps",
            "120", "--no-resize-window", "--device", DEVICE, "--max-glitches", "1000"]
    train_ablation.main(args, check_keys=quit_after(60))
    code = train_ablation.main(args + ["--fresh"], check_keys=lambda: False)
    moved = [x for x in os.listdir(os.path.dirname(d)) if "_incomplete_" in x]
    check(code == 0 and len(moved) == 1, "--fresh starts over")
    d = os.path.join(root, "resume_stop_at", "seed0")
    args = ["--run-dir", d, "--max-steps", "150", "--batch-size", "16", "--capacity", "200", "--max-episode-steps",
            "120", "--no-resize-window", "--device", DEVICE, "--max-glitches", "1000"]
    code1 = train_ablation.main(args + ["--stop-at-step", "70"], check_keys=lambda: False)
    info = json.load(open(os.path.join(d, "resume.json")))
    code2 = train_ablation.main(args, check_keys=lambda: False)
    summ = json.load(open(os.path.join(d, "summary.json")))
    check(code1 == 2 and info["global_step"] == 70 and code2 == 0 and summ["resumes"] == 1
          and summ["stop_reason"] == "budget",
          "--stop-at-step 70 quits like q at step 70; the re-run without it finishes")
    d = os.path.join(root, "resume_extend", "seed0")
    args = ["--run-dir", d, "--batch-size", "16", "--capacity", "200", "--max-episode-steps", "120",
            "--no-resize-window", "--device", DEVICE, "--max-glitches", "1000", "--keep-resume"]
    code1 = train_ablation.main(args + ["--max-steps", "150"], check_keys=lambda: False)
    s1 = json.load(open(os.path.join(d, "summary.json")))
    info = json.load(open(os.path.join(d, "resume.json")))
    n1 = len(rows(os.path.join(d, "episodes.csv")))
    os.remove(os.path.join(d, "DONE"))  # extend: 150 -> 300 steps
    code2 = train_ablation.main(args + ["--max-steps", "300"], check_keys=lambda: False)
    ep = rows(os.path.join(d, "episodes.csv"))
    s2 = json.load(open(os.path.join(d, "summary.json")))
    check(code1 == 0 and info["global_step"] == s1["global_step"] >= 150 and info["episode"] == n1
          and code2 == 0 and s2["stop_reason"] == "budget" and s2["global_step"] >= 300 and s2["resumes"] == 1
          and [int(r["episode"]) for r in ep] == list(range(len(ep))) and len(ep) > n1
          and os.path.exists(os.path.join(d, "resume.pt")),
          "--keep-resume keeps the final state; deleting DONE and raising --max-steps extends the run "
          "(%d -> %d episodes)" % (n1, len(ep)))
    GAME.rng.setstate(game_rng)


def check_extend(C, train_ablation, evaluate, root):
    print("\n[3f] extend_runs.py: copy a finished run, continue it to a larger budget, evaluate")
    import csv as _csv
    import extend_runs as X
    game_rng = GAME.rng.getstate()

    def rows(p):
        if not os.path.exists(p):
            return []
        with open(p, newline="") as f:
            return list(_csv.DictReader(f))

    def listing(d):
        return sorted((os.path.relpath(os.path.join(a, f), d), os.path.getmtime(os.path.join(a, f)))
                      for a, _, fs in os.walk(d) for f in fs)

    fake = ["--no-resize-window", "--device", DEVICE, "--max-glitches", "1000"]
    src = os.path.join(root, "ext_src", "double_per", "seed1")
    # best window 1: best.pt needs that many win/loss episodes, and how many of the fake game's episodes
    # end in a loss rather than a 120-step truncation depends on what the agent learned
    small = ["--batch-size", "16", "--capacity", "200", "--max-episode-steps", "120", "--best-window", "1"]
    train_ablation.main(["--run-dir", src, "--double", "1", "--per", "1", "--dueling", "0", "--seed", "1",
                         "--max-steps", "150", "--keep-resume"] + small + fake, check_keys=lambda: False)
    evaluate.main(["--run-dir", src, "--episodes", "2", "--no-resize-window", "--device", DEVICE], check_keys=lambda: False)
    plain = os.path.join(root, "ext_src", "dqn", "seed1")
    train_ablation.main(["--run-dir", plain, "--max-steps", "100"] + small + fake, check_keys=lambda: False)
    check(X.check_source(src) is None and "resume.pt" in (X.check_source(plain) or ""),
          "check_source: a --keep-resume run can be extended, one without resume.pt cannot")
    before = listing(src)
    ep_src = rows(os.path.join(src, "episodes.csv"))

    dst = os.path.join(root, "ext_long", "double_per", "seed1")
    X.prepare_copy(src, dst, say=lambda m: None)
    ev = os.path.join(dst, "eval_80k")
    check(all(os.path.exists(os.path.join(dst, f)) for f in ("DONE_80k", "summary_80k.json", "final_80k.pt",
                                                             "config_80k.json", "resume.pt", X.COPY_OK))
          and not any(os.path.exists(os.path.join(dst, f)) for f in ("DONE", "final.pt", "eval.csv", "EVAL_DONE"))
          and len(rows(os.path.join(ev, "eval.csv"))) == 2 and os.path.exists(os.path.join(ev, "EVAL_DONE"))
          and not glob.glob(os.path.join(dst, "damage_frames", "eval_*")),
          "copy: 80k results set aside (DONE_80k, final_80k.pt, eval_80k/ incl. eval frames)")
    check(X.prepare_copy(src, dst, say=lambda m: None) is False, "copy is done only once")

    # refusals leave the folder untouched instead of starting over
    bad = os.path.join(root, "ext_long", "double_per", "seed1_lr")
    shutil.copytree(dst, bad)
    b0 = listing(bad)
    code_lr = train_ablation.main(X.train_argv(bad, 300) + fake + ["--lr", "0.001"], check_keys=lambda: False)
    os.remove(os.path.join(bad, "resume.pt"))
    code_nr = train_ablation.main(X.train_argv(bad, 300) + fake, check_keys=lambda: False)
    check(code_lr == 5 and code_nr == 5 and
          [f for f, _ in listing(bad)] == [f for f, _ in b0 if f != "resume.pt"]
          and not [x for x in os.listdir(os.path.dirname(bad)) if "_incomplete_" in x],
          "--must-resume: different settings / no resume.pt -> exit 5, nothing renamed or started")

    code = train_ablation.main(X.train_argv(dst, 300, "double_per seed1 ->300", "ext 1/1") + fake,
                               check_keys=lambda: False)
    ep = rows(os.path.join(dst, "episodes.csv"))
    summ = json.load(open(os.path.join(dst, "summary.json")))
    same = [{k: r[k] for k in ("episode", "global_step", "return", "outcome")} for r in ep[:len(ep_src)]] == \
           [{k: r[k] for k in ("episode", "global_step", "return", "outcome")} for r in ep_src]
    check(code == 0 and os.path.exists(os.path.join(dst, "DONE")) and summ["global_step"] >= 300
          and summ["resumes"] == 1 and len(ep) > len(ep_src) and same
          and [int(r["episode"]) for r in ep] == list(range(len(ep))) and os.path.exists(os.path.join(dst, "resume.pt")),
          "continued from the copy to 300 steps (%d -> %d episodes, the first %d identical to the source)"
          % (len(ep_src), len(ep), len(ep_src)))
    code = evaluate.main(["--run-dir", dst, "--episodes", "2", "--no-resize-window", "--device", DEVICE],
                         check_keys=lambda: False)
    check(code == 0 and len(rows(os.path.join(dst, "eval.csv"))) == 2 and len(rows(os.path.join(ev, "eval.csv"))) == 2,
          "the extended run gets a fresh eval; the 80k eval in eval_80k/ is kept")
    final_rows = rows(os.path.join(dst, "eval.csv"))
    final_frames = sorted(glob.glob(os.path.join(dst, "damage_frames", "eval_ep*.png")))
    code = evaluate.main(["--run-dir", dst, "--episodes", "2", "--checkpoint", "best.pt", "--tag", "best",
                          "--no-resize-window", "--device", DEVICE], check_keys=lambda: False)
    best_rows = rows(os.path.join(dst, "eval_best.csv"))
    best_frames = glob.glob(os.path.join(dst, "damage_frames", "eval_best_ep*.png"))
    check(code == 0 and len(best_rows) == 2 and all(r["checkpoint"] == "best.pt" for r in best_rows)
          and os.path.exists(os.path.join(dst, "EVAL_BEST_DONE")) and os.path.exists(os.path.join(dst, "eval_best_meta.json"))
          and rows(os.path.join(dst, "eval.csv")) == final_rows and len(best_frames) > 0
          and sorted(glob.glob(os.path.join(dst, "damage_frames", "eval_ep*.png"))) == final_frames,
          "--checkpoint best.pt --tag best: eval_best.csv + EVAL_BEST_DONE, eval.csv and its frames untouched")
    # re-running the default eval archives only the default eval, not the best.pt one
    evaluate.main(["--run-dir", dst, "--episodes", "1", "--no-resize-window", "--device", DEVICE], check_keys=lambda: False)
    check(rows(os.path.join(dst, "eval_best.csv")) == best_rows and os.path.exists(os.path.join(dst, "EVAL_BEST_DONE"))
          and sorted(glob.glob(os.path.join(dst, "damage_frames", "eval_best_ep*.png"))) == sorted(best_frames)
          and len(rows(os.path.join(dst, "eval.csv"))) == 1 and glob.glob(os.path.join(dst, "eval.csv.old_*")),
          "a new default eval archives eval.csv only; eval_best.csv and eval_best_* frames stay")
    check(listing(src) == before, "the source (80k ablation) folder is not changed at all")
    out = subprocess.run([sys.executable, os.path.join(HERE, "extend_runs.py"), "--plan", "--configs", "double_per",
                          "--seeds", "1", "--runs-root", os.path.join(root, "ext_src"),
                          "--out-root", os.path.join(root, "ext_long")], capture_output=True, text=True).stdout
    check("1/1  double_per" in out and "train done, eval todo" not in out and " done" in out,
          "extend_runs --plan: " + out.strip())
    GAME.rng.setstate(game_rng)


def main():
    # start clean: leftover DONE runs from an earlier selftest would make every check below skip training
    for d in ("selftest_runs", "selftest_analysis"):
        shutil.rmtree(os.path.join(HERE, d), ignore_errors=True)
    install_fakes()
    import ablation_common as C
    import evaluate
    import train_ablation
    from model import DQN_action, DQN_move
    from run_experiments import CONFIGS
    from analyze import read_csv

    print("device:", DEVICE, "| torch", torch.__version__)

    print("\n[1] old checkpoints still load into the (default dueling) model")
    for cls, n, f in ((DQN_action, 5, "checkpoints/best_action_model.pt"), (DQN_move, 3, "checkpoints/best_move_model.pt")):
        if os.path.exists(f):
            try:
                cls(n).load_state_dict(torch.load(f, map_location="cpu"))
                check(True, f)
            except Exception as e:
                check(False, "%s: %s" % (f, e))
        else:
            print("  skip  ", f, "not found")

    print("\n[2] Double DQN target uses s' (not s) and the plain-DQN target is a max")
    cfg = dict(dueling=1, double=1, lr=1e-4, gamma=0.9, batch_size=4, tau=0.5)
    L = C.Learner(cfg, DEVICE)
    bt = dict(state=torch.zeros(4, 4, 128, 128, device=DEVICE), new_state=torch.ones(4, 4, 128, 128, device=DEVICE),
              boss=torch.full((4, 1), .5, device=DEVICE), new_boss=torch.full((4, 1), .4, device=DEVICE),
              player=torch.full((4, 1), .5, device=DEVICE), new_player=torch.full((4, 1), .4, device=DEVICE),
              action=torch.zeros(4, dtype=torch.int64, device=DEVICE), move=torch.zeros(4, dtype=torch.int64, device=DEVICE),
              reward=torch.ones(4, device=DEVICE), done=torch.zeros(4, device=DEVICE))
    w = torch.ones(4, device=DEVICE)
    with torch.no_grad():
        a_next = L.action_net(bt["new_state"], bt["new_boss"], bt["new_player"]).argmax(1)
        exp_y = 1 + 0.9 * L.action_tgt(bt["new_state"], bt["new_boss"], bt["new_player"]).gather(1, a_next[:, None]).squeeze(1)
        q = L.action_net(bt["state"], bt["boss"], bt["player"])[:, 0]
    loss, td = L._action_loss(bt, w)
    check(np.allclose(td, (exp_y - q).abs().cpu().numpy(), atol=1e-4), "double target = r + γ Q_tgt(s', argmax_a Q(s', a))")
    L.cfg["double"] = 0
    with torch.no_grad():
        exp_y = 1 + 0.9 * L.action_tgt(bt["new_state"], bt["new_boss"], bt["new_player"]).max(1).values
    loss, td = L._action_loss(bt, w)
    check(np.allclose(td, (exp_y - q).abs().cpu().numpy(), atol=1e-4), "vanilla target = r + γ max_a Q_tgt(s', a)")
    bt["done"] = torch.ones(4, device=DEVICE)
    loss, td = L._action_loss(bt, w)
    check(np.allclose(td, (1 - q).abs().cpu().numpy(), atol=1e-4), "terminal transitions do not bootstrap")
    nd = C.Learner(dict(cfg, dueling=0), DEVICE)
    check(not hasattr(nd.action_net, "v") and hasattr(nd.action_net, "q"), "dueling=0 builds a plain Q head")

    print("\n[3] train every config for a few hundred steps")
    root = os.path.join(HERE, "selftest_runs")
    t_cfg = {}
    # 25 resets x 8% can give no glitch at all (~12%, seen 2026-10-31 14:19): force one on the 2nd reset
    # of the first config (not the 1st: the preflight right after it would stop the run)
    GAME.force_glitch_in = 2
    for name, (double, per, dueling) in CONFIGS.items():
        d = os.path.join(root, name, "seed0")
        t0 = time.time()
        code = train_ablation.main(
            ["--run-dir", d, "--double", str(double), "--per", str(per), "--dueling", str(dueling), "--seed", "0",
             "--max-steps", "400", "--batch-size", "32", "--capacity", "400", "--max-episode-steps", "120",
             "--damage-frame-prob", "0.1", "--no-resize-window", "--device", DEVICE, "--save-every", "2",
             "--max-glitches", "1000"],  # the fake game glitches often on purpose; RunGuard is tested below
            check_keys=lambda: False)
        t_cfg[name] = time.time() - t0
        rows = read_csv(os.path.join(d, "episodes.csv"))
        losses = [r["mean_loss_action"] for r in rows if isinstance(r.get("mean_loss_action"), float)]
        check(code == 0 and os.path.exists(os.path.join(d, "DONE")) and os.path.exists(os.path.join(d, "final.pt")),
              "%s: finished (%d episodes, %.0fs)" % (name, len(rows), t_cfg[name]))
        check(len(losses) > 0 and all(math.isfinite(x) for x in losses), "%s: losses finite" % name)
        check(os.path.getsize(os.path.join(d, "damage_events.csv")) > 200, "%s: hits logged" % name)
    outcomes = {r["outcome"] for n in CONFIGS for r in read_csv(os.path.join(root, n, "seed0", "episodes.csv"))}
    check("loss" in outcomes, "losses recorded (%s)" % sorted(outcomes))
    check("glitch" in outcomes, "glitched episodes are detected and skipped")
    all_rows = [r for n in CONFIGS for r in read_csv(os.path.join(root, n, "seed0", "episodes.csv"))]
    check(all(float(r["boss_hp_frac_end"]) > 0 for r in all_rows if r["outcome"] == "loss"),
          "losses keep the last real boss HP (boss pointer reads 0 after death)")
    mk = lambda win, prev_b, steps: C.is_glitch_win(C.StepResult(
        0, win, win, None, None, 100, 100, prev_b, 0, 0, 0, 0, BOSS_MAX), steps)
    check(mk(True, 0.30 * BOSS_MAX, 200) and mk(True, BOSS_MAX, 1) and not mk(True, 0.02 * BOSS_MAX, 200)
          and not mk(False, BOSS_MAX, 200), "a win straight from high boss HP counts as a glitch")

    def guard_episodes(outcomes_steps, **kw):
        g = C.RunGuard(preflight_s=0, **kw)
        return lambda: [g.check_episode(o, s) for o, s in outcomes_steps]
    normal = ([("loss", 400)] * 4 + [("glitch", 1)] + [("loss", 400)] * 5 + [("glitch", 2)]
              + [("loss", 5), ("win", 600), ("truncated", 5000)] + [("loss", 400)] * 8)
    check(not raises(guard_episodes(normal)), "RunGuard: normal episodes pass (2 glitches per 10, one short death)")
    check(raises(guard_episodes([("loss", 3)] * 5)), "RunGuard: 5 instant deaths in a row stop the run")
    check(raises(guard_episodes([("glitch", 1), ("loss", 400)] * 2 + [("glitch", 1)])),
          "RunGuard: 3 glitches in 10 episodes stop the run")

    class _HpReader:
        def __init__(self, p, b):
            self.p, self.b = p, b
        def get_self_hp(self):
            return self.p
        def get_boss_hp(self):
            return self.b
    def fake_session(p, b, read_p=None, read_b=None):
        return types.SimpleNamespace(player_max_hp=p, boss_max_hp=b, player_hp=p, boss_hp=b,
                                     hp=_HpReader(p if read_p is None else read_p, b if read_b is None else read_b),
                                     screen=types.SimpleNamespace(grab=lambda: None), state=None)
    g = C.RunGuard(preflight_s=0.2)
    check(g.after_reset(fake_session(PLAYER_MAX, BOSS_MAX)) and g.preflight_done, "RunGuard: good reset + preflight pass")
    check(raises(lambda: C.RunGuard(preflight_s=0.2).after_reset(fake_session(PLAYER_MAX, BOSS_MAX, read_b=0))),
          "RunGuard: preflight stops when the boss HP reads 0 while idle")
    g = C.RunGuard(preflight_s=0, expect_player_hp=PLAYER_MAX)
    check(not g.after_reset(fake_session(1, BOSS_MAX)) and g.after_reset(fake_session(PLAYER_MAX, BOSS_MAX)),
          "RunGuard: one bad reset is tolerated")
    check(raises(lambda: [g.after_reset(fake_session(PLAYER_MAX * 3, BOSS_MAX)) for _ in range(3)]),
          "RunGuard: a different player max HP for 3 resets in a row stops the run")

    code = train_ablation.main(["--run-dir", os.path.join(root, "dqn", "seed0"), "--no-resize-window"], check_keys=lambda: False)
    check(code == 0, "re-running a DONE run is skipped")
    partial = os.path.join(root, "partial", "seed0")
    os.makedirs(partial, exist_ok=True)
    open(os.path.join(partial, "episodes.csv"), "w").write("junk\n")
    train_ablation.main(["--run-dir", partial, "--max-steps", "50", "--no-resize-window", "--device", DEVICE,
                         "--capacity", "100", "--batch-size", "8"], check_keys=lambda: False)
    moved = [x for x in os.listdir(os.path.join(root, "partial")) if "_incomplete_" in x]
    check(len(moved) == 1, "an unfinished run folder is moved aside, not mixed")
    check(sys.modules["speedhack"].calls and set(sys.modules["speedhack"].calls) == {2.0},
          "training sets the game speed to 2x through speedhack.py")
    import json as _json
    _cfg = _json.load(open(os.path.join(root, "dqn", "seed0", "config.json")))
    check(_cfg["game_speed"] == 2.0, "game speed recorded in config.json")
    check(_cfg.get("reward") == "race" and _cfg.get("reward_lambda") == 1.0 and _cfg.get("reward_win_bonus") == 0.0,
          "default reward is race (lambda 1, no win bonus), recorded in config.json")
    check(_cfg.get("env", {}).get("torch") == torch.__version__, "python / torch / dxcam versions recorded in config.json")

    print("\n[3d] training progress display (console line + window title)")
    clk = [1000.0]
    pg = C.Progress(1000, "double_per seed0", "3/13", clock=lambda: clk[0], set_title=False)
    for st in range(1, 101):
        clk[0] += 0.1
        pg.update(st, 2)
    check(abs(pg.steps_per_s() - 10) < 1e-6 and abs(pg.eta_s(100) - 90) < 1e-6,
          "speed from recent steps: 10 steps/s, 900 left -> ETA 90 s")
    line = pg.prefix(100)
    check(line.startswith("[3/13 double_per seed0] 100/1000 (10.0%) left 900 ETA 1m"), "progress line: " + line)
    check("3/13" in pg.title(100, 2) and "ep 2" in pg.title(100, 2), "window title: " + pg.title(100, 2))
    clk[0] += 300
    pg.update(101, 2)
    check(pg.steps_per_s() is None and "ETA ?" in pg.prefix(101), "a pause (p) restarts the speed estimate")
    check(C.Progress.fmt_eta(2 * 3600 + 25 * 60) == "ETA 2h25m", "ETA in hours")
    check(pg.remaining(1200) == 0 and "(100.0%)" in pg.prefix(1200), "past the budget: 0 left, 100%")
    check(train_ablation.default_label(os.path.join("runs", "double_per", "seed0")) == "double_per seed0",
          "default label from --run-dir")
    check(len(C.fit_console("x" * 500)) < 500, "status line is cut to the console width")
    out = subprocess.run([sys.executable, os.path.join(HERE, "run_experiments.py"), "--plan",
                          "--runs-root", os.path.join(root, "_plan")], capture_output=True, text=True).stdout
    check(" 1/13  random" in out and "13/13  double_per_dueling" in out, "run_experiments --plan numbers the queue")
    out = subprocess.run([sys.executable, os.path.join(HERE, "run_experiments.py"), "--plan", "--random-last", "1",
                          "--configs", "double_per_dueling", "double_per", "dqn", "double",
                          "--runs-root", os.path.join(root, "_plan")], capture_output=True, text=True).stdout
    check(" 1/13  double_per_dueling" in out and "13/13  random" in out,
          "--random-last 1 puts the random baseline last, --configs sets the order within a seed")

    print("\n[3b] screen capture outage (monitor off / screen locked) during training")
    SCREEN_LOSE_AT.clear()
    SCREEN_LOSE_AT.update({150, 420})
    d = os.path.join(root, "capture_lost", "seed0")
    code = train_ablation.main(["--run-dir", d, "--max-steps", "600", "--batch-size", "32", "--capacity", "600",
                                "--max-episode-steps", "120", "--no-resize-window", "--device", DEVICE,
                                "--max-glitches", "1000", "--seed", "1"], check_keys=lambda: False)
    rows = read_csv(os.path.join(d, "episodes.csv"))
    lost_rows = [r for r in rows if r["outcome"] == "capture_lost"]
    check(code == 0 and os.path.exists(os.path.join(d, "DONE")) and len(lost_rows) == 2,
          "training survives 2 outages; those episodes are logged as capture_lost (%d) and the run finishes"
          % len(lost_rows))
    SCREEN_LOSE_AT.clear()
    g = C.RunGuard(preflight_s=0)
    check(not raises(lambda: [g.check_episode(o, 300) for o in ["capture_lost", "loss", "loss", "capture_lost"]]),
          "RunGuard: 2 capture outages in 10 episodes are tolerated")
    check(raises(lambda: [g.check_episode(o, 300) for o in ["loss", "capture_lost"]]),
          "RunGuard: 3 capture outages in 10 episodes stop the run")
    check_race_reward(C)
    check_enrage(C, train_ablation, evaluate, root)
    check_real_getscreen()
    check_resume(C, train_ablation, root)
    check_snapshots(C, train_ablation, evaluate, root)
    check_prepare_extension(C, train_ablation, evaluate, root)
    check_extend(C, train_ablation, evaluate, root)

    print("\n[4] evaluate every config + random baseline")
    for name in CONFIGS:
        d = os.path.join(root, name, "seed0")
        code = evaluate.main(["--run-dir", d, "--episodes", "4", "--no-resize-window", "--device", DEVICE],
                             check_keys=lambda: False)
        check(code == 0 and len(read_csv(os.path.join(d, "eval.csv"))) == 4, "%s: 4 eval episodes" % name)
        ev_rows, st = read_csv(os.path.join(d, "eval.csv")), read_csv(os.path.join(d, "eval_steps.csv"))
        bh = read_csv(os.path.join(d, "eval_boss_hits.csv"))
        n_steps = sum(int(r["steps"]) for r in ev_rows if r["outcome"] != "capture_lost")
        check(len(st) == n_steps and all(r["q_taken"] not in ("", None) for r in st) and
              all(r["q_" + r["action"]] == r["q_taken"] for r in st),
              "%s: step log has one row per step with Q-values (%d rows, %d steps)" % (name, len(st), n_steps))
        boss_dmg = sum(float(r["boss_damage"]) for r in st)
        check(len(bh) > 0 and abs(sum(float(r["boss_damage"]) for r in bh) - boss_dmg) < 1e-6 and
              len(bh) == sum(float(r["boss_damage"]) > 0 for r in st),
              "%s: boss-hit log matches the step log (%d hits)" % (name, len(bh)))
    d = os.path.join(root, "random", "seed0")
    SCREEN_LOSE_AT.update({60})  # an outage in the first eval episode: it is logged and replaced
    code = evaluate.main(["--random", "--run-dir", d, "--episodes", "4", "--no-resize-window"], check_keys=lambda: False)
    SCREEN_LOSE_AT.clear()
    ev = [r["outcome"] for r in read_csv(os.path.join(d, "eval.csv"))]
    check(code == 0 and os.path.exists(os.path.join(d, "EVAL_DONE")), "random baseline")
    check(ev.count("capture_lost") == 1 and len(ev) == 5,
          "eval: an episode with a capture outage is logged and replaced (%s)" % ev)
    # quit with q in the middle of episode 3, then re-run: the eval continues instead of starting over
    d = os.path.join(root, "random_resume", "seed0")
    ev_path, dmg_path = os.path.join(d, "eval.csv"), os.path.join(d, "eval_damage_events.csv")

    def quit_mid_third():  # q right after the first hit of the 3rd episode
        return any(int(r["episode"]) >= 2 for r in read_csv(dmg_path))
    eargs = ["--random", "--run-dir", d, "--episodes", "4", "--no-resize-window", "--seed", "3"]
    # no random glitches in the eval-resume checks below (they count rows / episodes): e.g. a glitched
    # 3rd episode has no hit, so q would only come in the 4th
    # (seen 2026-10-31 14:29: whether that happens depended on the earlier, GPU-nondeterministic runs)
    GAME.glitch_prob = 0.0
    code1 = evaluate.main(eargs, check_keys=quit_mid_third)
    first = read_csv(ev_path)
    cut = [r for r in read_csv(dmg_path) if int(r["episode"]) == 2]
    cut_frames = [r["frames"] for r in cut if r.get("frames")]
    code2 = evaluate.main(eargs, check_keys=lambda: False)
    ev = read_csv(ev_path)
    eps = [int(r["episode"]) for r in ev]
    check(code1 == 2 and len(first) == 2 and code2 == 0 and os.path.exists(os.path.join(d, "EVAL_DONE")),
          "eval quit with q resumes on re-run (exit %s, %d rows; then exit %s)" % (code1, len(first), code2))
    check(len(ev) == 4 and ev[:2] == first and eps == sorted(set(eps)) and int(ev[-1]["global_step"]) > int(first[-1]["global_step"]),
          "resumed eval keeps the first 2 episodes and adds 2 more (episodes %s)" % eps)
    dmg_eps = {int(r["episode"]) for r in read_csv(dmg_path)}
    check(len(cut) > 0 and dmg_eps <= set(eps) and
          all(os.path.exists(os.path.join(d, "damage_frames", "_unfinished_episodes", f)) for f in cut_frames),
          "hits of the cut-off episode (%d) are dropped, their frames moved aside" % len(cut))
    missing = [r["frames"] for r in read_csv(dmg_path) if r.get("frames") and not os.path.exists(os.path.join(d, "damage_frames", r["frames"]))]
    check(not missing, "every logged hit still has its frame (%d missing)" % len(missing))
    st = read_csv(os.path.join(d, "eval_steps.csv"))
    st_eps = {int(r["episode"]) for r in st}
    n_steps = sum(int(r["steps"]) for r in ev if r["outcome"] != "capture_lost")
    check(st_eps <= set(eps) and len(st) == n_steps and all(r["q_taken"] == "" and r["explore"] == 1 for r in st),
          "resumed eval: steps of the cut-off episode dropped (%d rows, %d steps), random agent has no Q" % (len(st), n_steps))
    code3 = evaluate.main(eargs[:4] + ["1", "--no-resize-window", "--seed", "3"], check_keys=lambda: False)
    olds = [f for f in os.listdir(d) if f.startswith("eval.csv.old_")]
    old_frames = os.path.join(d, "damage_frames", "eval_" + olds[0][len("eval.csv."):]) if olds else ""
    check(code3 == 0 and len(read_csv(ev_path)) == 1 and len(olds) == 1 and os.path.isdir(old_frames) and
          len(os.listdir(old_frames)) > 0, "re-running a finished eval starts over and keeps the old one + its frames (%s)" % olds)
    one = eargs[:4] + ["3", "--no-resize-window", "--seed", "3"]
    evaluate.main(one, check_keys=lambda: len(read_csv(ev_path)) >= 1)  # unfinished: 1 of 3 episodes
    code4 = evaluate.main(one + ["--game-speed", "1"], check_keys=lambda: False)  # different settings
    meta = json.load(open(os.path.join(d, "eval_meta.json")))
    olds = [f for f in os.listdir(d) if f.startswith("eval.csv.old_")]
    check(code4 == 0 and len(read_csv(ev_path)) == 3 and meta["game_speed"] == 1.0 and len(olds) == 3,
          "an unfinished eval with different settings is archived, not mixed in (%d backups)" % len(olds))
    GAME.glitch_prob = 0.08  # end of the eval-resume checks that count rows

    ev_out = {r["outcome"] for n in CONFIGS for r in read_csv(os.path.join(root, n, "seed0", "eval.csv"))}
    check("win" in ev_out and "loss" in ev_out, "wins and losses both handled (%s)" % sorted(ev_out))
    frames = os.listdir(os.path.join(HERE, "selftest_runs", "double_per_dueling", "seed0", "damage_frames"))
    check(any(f.startswith("eval_") for f in frames), "hit frames saved during eval (%d files)" % len(frames))

    print("\n[5] analysis scripts")
    for script in ("analyze.py", "analyze_damage.py", "analyze_qvalues.py"):
        r = subprocess.run([sys.executable, script, "--runs-root", "selftest_runs", "--out", "selftest_analysis"],
                           capture_output=True, text=True)
        check(r.returncode == 0, script + ("" if r.returncode == 0 else "\n" + r.stderr[-1500:]))
    rep = open(os.path.join("selftest_analysis", "damage_report.md"), encoding="utf-8").read()
    found = [a for a in ATTACKS if ("~%d dmg" % a) in rep]
    check(len(found) == 3, "damage grouping recovers the 3 fake boss attacks %s" % ATTACKS)
    qrep = open(os.path.join("selftest_analysis", "qvalue_report.md"), encoding="utf-8").read()
    check("| Double + PER + Dueling |" in qrep and os.path.exists(os.path.join("selftest_analysis", "fig_q_calibration.png")),
          "Q-value report covers the trained configs")

    check_time_scale(C, root)

    print("\n[6] speed on this machine (no game; real runs are slower because of key presses/screen capture)")
    L = C.Learner(dict(dueling=1, double=1, lr=1e-4, gamma=0.99, batch_size=64, tau=1e-3), DEVICE)
    buf = C.ReplayBuffer(500, True, 0.6, 0.01, DEVICE)
    s = torch.rand(4, 128, 128, device=DEVICE)
    for _ in range(500):
        buf.append(C.Experience(s, 0, 0, 0.0, False, s, .5, .5, .5, .5))
    t0 = time.perf_counter()
    for _ in range(20):
        L.act(s, .5, .5)
    t_act = (time.perf_counter() - t0) / 20 * 1000
    t0 = time.perf_counter()
    for _ in range(10):
        L.optimize(buf, 0.5)
    t_opt = (time.perf_counter() - t0) / 10 * 1000
    print("  action selection %.1f ms, one training update (2 x batch 64) %.1f ms" % (t_act, t_opt))

    print("\n" + ("PASS - pipeline works. Delete selftest_runs/ and selftest_analysis/ when you like."
                  if not FAILS else "FAIL (%d):\n  - " % len(FAILS) + "\n  - ".join(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
