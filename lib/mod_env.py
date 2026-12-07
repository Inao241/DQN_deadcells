"""Lockstep Dead Cells environment through the RLBridge mod (dcmod/RLBridge).

ModSession has GameSession's interface (ablation_common.py), so train_ablation.py / evaluate.py run
on it unchanged (--backend mod). Differences to the screen-grab + memory-read env:

  - The game only runs when told to. One agent step = STEP_FRAMES (12) game frames with the old
    key timeline (lib/Actions.py: move key 1 frame, action key 6 frames, then the keys the old code
    left held), and the last 4 frames are the observation. Agent thinking / training time no longer
    lets the game run on, so the env is the same at any machine speed.
  - The observation is made in the mod from the GPU back buffer the way GetScreen made it from a
    screen grab: same crop of the game view, same gray weights, same 128x128 bilinear resize.
  - HP comes straight from the game (hero.life, boss.life), no pointer chains, no misreads.
  - Reset = load the boss room directly (training mode) and walk in, ~1 s.

The game must be running with the mod (dcmod/rebuild_and_launch.ps1). The first ModSession puts it
into training mode with the paper's loadout if it is not there yet.
"""
import base64
import ctypes
import json
import os
import socket
import tempfile
import time

import numpy as np
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WINDOW_TITLE = "Dead Cells with Core Modding"
WINDOW_CLASS = "SDL_app"   # the DCCM console window (e.g. a Windows Terminal tab) has the same title

# hxd key codes (= Windows VK codes for these keys)
LEFT, UP, RIGHT = 37, 38, 39
NUM_1, NUM_2 = 49, 50
SHIFT = 16              # the old L_SHIFT (VK 0xA0) arrives in the game as SHIFT; Roll is bound to it
# (game bindings, "bindings" command: Jump = Space/W/Up, Roll = Shift/Ctrl, weapon 1 = "1", weapon 2 = "2".
# Jump and Roll are locked for the first ~0.5 s after the walk-in, as in the old env.)

LOADOUT = dict(items=["NunchuckPan", "WarriorShield", "P_DmgKill"],
               brutality=15, tactics=7, survival=7, level=None)
BOSS_LEVEL = "Bridge"   # the Concierge's arena (training door dest)

# Old timeline at 60 fps game time (lib/timing.gsleep(x) = 2x s game time):
MOVE_FRAMES = 1         # Move_*: gsleep(0.01) = 1.2 frames
ACTION_FRAMES = 6       # every action: gsleep(0.05) = 6 frames
STEP_FRAMES = 12        # old mean step 65.5 ms real at 3x = 197 ms game = 12 frames (keys + grab + train)
OBS_FRAMES = 4          # GetScreen.grab: 4 consecutive frames, the last ones of the step
WALK_PAST_X = 48.0      # Bridge: the boss intro holds the hero at x 46.6; past 48 = intro over
WALK_MAX_FRAMES = 3000
STUCK_FRAMES = 600      # right held this long, hero free to move but not moving -> input is stuck

# GetScreen crop (window 960x540, rows 150:400, all columns) in game-view coordinates: in that
# window the game view was x 53..906, y 31..531 (window pixels)
CROP_VIEW = (-53 / 853, 119 / 500, 907 / 853, 369 / 500)   # x0, y0, x1, y1


class Bridge:
    """JSON-lines client of the RLBridge mod."""

    def __init__(self, port=5555, timeout=60.0):
        self.port = port
        try:
            self.sock = socket.create_connection(("127.0.0.1", port), timeout=timeout)
        except OSError as e:   # RuntimeError = a game error to the training scripts (exit code 3)
            raise RuntimeError("RLBridge not reachable on port %d (is the modded game running?): %s" % (port, e))
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.f = self.sock.makefile("rwb")

    def call(self, **msg):
        try:
            self.f.write((json.dumps(msg) + "\n").encode())
            self.f.flush()
            line = self.f.readline()
        except OSError as e:   # reset / timeout: the game crashed or hangs
            raise RuntimeError("RLBridge connection lost (did the game crash? see "
                               "coremod/core/host/last_error.txt): %r" % e)
        if not line:
            raise RuntimeError("RLBridge closed the connection (did the game exit?)")
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError("RLBridge: " + reply["error"].splitlines()[0])
        return reply

    def close(self):
        try:
            self.call(cmd="release")
        except Exception:
            pass
        self.sock.close()


def run_until(b, cond, chunk=10, max_frames=6000, what=""):
    s = b.call(cmd="state")
    n = 0
    while not cond(s):
        if n >= max_frames:
            raise RuntimeError("%s: not reached after %d frames, state %s" % (what, n, s))
        s = b.call(cmd="step", down=[], frames=chunk)
        n += chunk
    return s, n


def ensure_training_loadout(b, loadout=LOADOUT, verbose=True):
    """Training mode with the paper's loadout, from the main menu or from wherever the hero is."""
    s = b.call(cmd="state")
    inv = b.call(cmd="inventory") if s["hero"] else None
    if not inv or not inv.get("training"):
        b.call(cmd="step", down=[], frames=300)      # let the main menu come up
        b.call(cmd="train")
        run_until(b, lambda s: s["hero"] is not None and s["level"], chunk=30, what="training game")
        b.call(cmd="step", down=[], frames=600)      # the level transition re-inits the hero
        inv = b.call(cmd="inventory")
    equipped = sorted(i["kind"] for i in inv["items"] if i["equipped"])
    want = sorted(k for k in loadout["items"] if not k.startswith("P_"))
    ok = (all(k in equipped for k in want) and sorted(inv["perks"]) == sorted(k for k in loadout["items"] if k.startswith("P_"))
          and (inv["brutality"], inv["tactics"], inv["survival"]) == (loadout["brutality"], loadout["tactics"], loadout["survival"]))
    if not ok:
        r = b.call(cmd="loadout", **loadout)
        if r["failed"]:
            raise RuntimeError("loadout failed: %s" % r["failed"])
        b.call(cmd="step", down=[], frames=120)
        inv = b.call(cmd="inventory")
    if verbose:
        print("training loadout: %s, scrolls %d/%d/%d, HP %d" % (
            [i["kind"] for i in inv["items"] if i["equipped"]] + inv["perks"],
            inv["brutality"], inv["tactics"], inv["survival"], inv["maxLife"]))
    return inv


def set_window_size(w=960, h=540):
    """Same window size as the old env (GameSession resized the game window to 960x540).
    True if the size it renders at changed (resized or un-maximized)."""
    try:
        import win32gui
        hwnd = win32gui.FindWindow(WINDOW_CLASS, WINDOW_TITLE)
        if hwnd:
            # minimized: its rect is not its size; maximized: MoveWindow would not un-maximize it
            zoomed = bool(ctypes.windll.user32.IsZoomed(hwnd))
            if win32gui.IsIconic(hwnd) or zoomed:
                win32gui.ShowWindow(hwnd, 4)   # SW_SHOWNOACTIVATE: restore without taking focus
                time.sleep(0.3)
            l, t, r, bt = win32gui.GetWindowRect(hwnd)
            if (r - l, bt - t) != (w, h):
                win32gui.MoveWindow(hwnd, l, t, w, h, True)
                return True
            return zoomed
    except ImportError:
        pass
    return False


def game_client_size():
    """(w, h) of the game window's client area, or None if it is not found."""
    try:
        import win32gui
        hwnd = win32gui.FindWindow(WINDOW_CLASS, WINDOW_TITLE)
        if hwnd:
            l, t, r, b = win32gui.GetClientRect(hwnd)
            return r - l, b - t
    except ImportError:
        pass
    return None


def find_game_view(rgba):
    """Bounding box (x0, y0, x1, y1) of the game picture in a back buffer: the black bars around
    it are exactly 0."""
    lit = rgba[:, :, :3].max(axis=2) > 0
    cols, rows = np.flatnonzero(lit.any(axis=0)), np.flatnonzero(lit.any(axis=1))
    h, w = lit.shape
    if len(cols) == 0:
        return 0, 0, w, h
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


class _Hp:
    """GameSession.hp stand-in for RunGuard: exact values from the game."""

    def __init__(self, session):
        self.s = session

    def get_self_hp(self):
        h = self.s.bridge.call(cmd="state")["hero"]
        return h["life"] if h else 0

    def get_boss_hp(self):
        bo = self.s.bridge.call(cmd="state")["boss"]
        return bo["life"] if bo else 0


class _Screen:
    """GameSession.screen stand-in (RunGuard.preflight re-grabs after polling HP): the game does
    not run between calls, so the last observation is still the current one."""

    def __init__(self, session):
        self.s = session

    def grab(self):
        return self.s.state


class _Actions:
    """GameSession.Actions stand-in: train_ablation only calls Nothing() (release all keys)."""

    def __init__(self, session):
        self.s = session

    def Nothing(self):
        self.s.bridge.call(cmd="release")


class ModSession:
    def __init__(self, port=5555, reward="race", reward_lambda=1.0, reward_win_bonus=0.0,
                 resize_window=True, verbose=True, **_ignored):
        from ablation_common import REWARD_MODES
        if reward != "race":
            raise ValueError("the mod env implements the race reward only, not %r (one of %s)" % (reward, REWARD_MODES))
        self.reward_lambda, self.reward_win_bonus = reward_lambda, reward_win_bonus
        self.bridge = Bridge(port)
        self.hp = _Hp(self)
        self.Actions = _Actions(self)
        self.screen = _Screen(self)
        self.n_reward_misreads = 0
        self.n_resets, self.reset_s, self.n_reset_recoveries = 0, 0.0, 0
        self.n_walk_extended, self.walk_extra_s = 0, 0.0
        self.state = None
        self.player_hp = self.boss_hp = self.player_max_hp = self.boss_max_hp = None
        self.boss_start_frac = 1.0
        self.deaths = 0
        self.bridge.call(cmd="vsync", on=False)
        self.bridge.call(cmd="release")
        if resize_window and set_window_size():
            self.bridge.call(cmd="step", down=[], frames=10)   # let the engine pick up the new size
        self.inventory = ensure_training_loadout(self.bridge, verbose=verbose)
        self.crop = None
        self.verbose = verbose
        self.resize_window = resize_window
        self.backbuffer = None
        self.n_window_fixes = 0

    def _keep_window(self):
        """Put the game window back to 960x540 if someone resized / maximized it; the crop is in
        back-buffer pixels, so it is recalibrated (one extra rendered frame). True if it acted."""
        if not self.resize_window or not set_window_size():
            return False
        self.n_window_fixes += 1
        print("\ngame window was resized: set back to 960x540, recalibrating the observation")
        self.calibrate()
        return True

    # ------------------------------------------------------------------ observation
    def calibrate(self):
        """Find the game view in the back buffer (in the boss room, which has no black edges) and
        set the observation crop to the old one's place in it."""
        path = os.path.join(tempfile.gettempdir(), "rlbridge_%d.rgba" % self.bridge.port)
        client = game_client_size()
        for _ in range(10):   # the engine follows a resize at its next rendered frame
            r = self.bridge.call(cmd="rawshot", path=path)
            w, h = r["w"], r["h"]
            if not self.resize_window or client == (w, h):
                break
        rgba = np.fromfile(path, dtype=np.uint8).reshape(h, w, 4)
        os.remove(path)
        if self.resize_window and client != (w, h):
            # 2026-12-02: the console window has the game's title, got resized instead, and the
            # game rendered at 1280x720 - a different observation than the old env's 944x501
            raise RuntimeError("calibrate: back buffer %dx%d is not the game window's client area %s"
                               % (w, h, client))
        if self.backbuffer is not None and self.backbuffer != (w, h):
            print("\nWARNING: back buffer %dx%d, was %dx%d at the first calibration (window moved to a "
                  "monitor with other scaling?)" % ((w, h) + self.backbuffer))
        self.backbuffer = self.backbuffer or (w, h)
        vx0, vy0, vx1, vy1 = find_game_view(rgba)
        vw, vh = vx1 - vx0, vy1 - vy0
        cx0, cy0, cx1, cy1 = CROP_VIEW
        self.crop = dict(x0=vx0 + cx0 * vw, y0=vy0 + cy0 * vh, x1=vx0 + cx1 * vw, y1=vy0 + cy1 * vh, size=128)
        self.bridge.call(cmd="obs", **self.crop)
        if self.verbose:
            print("observation: back buffer %dx%d, game view x %d..%d y %d..%d, crop %s" % (
                w, h, vx0, vx1, vy0, vy1, {k: round(v) for k, v in self.crop.items()}))

    @staticmethod
    def _frames(reply):
        n = reply["nobs"]
        a = np.frombuffer(base64.b64decode(reply["obs"]), dtype=np.uint8).reshape(n, 128, 128)
        return torch.from_numpy(a.astype(np.float32) / 255.0).to(DEVICE)   # ToTensor: uint8 -> [0, 1]

    def _act(self, segments):
        return self.bridge.call(cmd="act", segments=segments, capture=OBS_FRAMES)

    # ------------------------------------------------------------------ GameSession interface
    def _goto_boss(self):
        b = self.bridge
        b.call(cmd="release")
        b.call(cmd="goto", level=BOSS_LEVEL)
        s, _ = run_until(b, lambda s: s["level"] == BOSS_LEVEL and s["boss"] is not None and s["hero"] is not None,
                         chunk=10, max_frames=3000, what="boss room")
        return s

    def _walk_in(self, s):
        """Hold right until the hero is past WALK_PAST_X. Returns (state, frames), or (state, None)
        if he is not there after WALK_MAX_FRAMES or ignores input (unlocked, no cinematic, and not
        moving for STUCK_FRAMES)."""
        b = self.bridge
        n, still, x_prev = 0, 0, None
        while s["hero"]["cx"] + s["hero"]["xr"] < WALK_PAST_X:
            if n >= WALK_MAX_FRAMES:
                return s, None
            s = b.call(cmd="step", down=[RIGHT], frames=10)
            n += 10
            x = s["hero"]["cx"] + s["hero"]["xr"]
            free = not s["hero"]["locked"] and s["cine"] is None
            still = still + 10 if free and x_prev is not None and abs(x - x_prev) < 1e-6 else 0
            x_prev = x
            if still >= STUCK_FRAMES:
                return s, None
        return s, n

    def _recover_input(self, s):
        """Seen once (2026-12-02), after a client disconnect: the hero ignored every key (not
        locked, no cinematic) and stayed so across gotos; a new training game fixed it."""
        b = self.bridge
        try:
            diag = b.call(cmd="controller")
        except Exception as e:   # older mod build without the command
            diag = repr(e)
        print("\nreset: hero stuck before the boss (state %s; controller %s): starting a new training game"
              % (s, diag))
        b.call(cmd="release")
        b.call(cmd="train")
        run_until(b, lambda s: s["hero"] is not None and s["level"], chunk=30, what="training game")
        b.call(cmd="step", down=[], frames=600)
        ensure_training_loadout(b, verbose=False)
        self.n_reset_recoveries += 1

    def reset(self):
        t0 = time.time()
        s = self._goto_boss()
        if self.crop is None:
            if self.resize_window:
                set_window_size()
            self.calibrate()
        else:
            self._keep_window()
        # Walk in (env._walk_in held right for 480 frames). When the hero can move after the load
        # depends on asset loading in wall-clock time, and the boss intro stops him at x 46.6 until
        # it is over, so hold right until he is past that point: every episode then starts at the
        # same moment of the fight (intro over, boss engaging), whatever the machine load.
        s, n = self._walk_in(s)
        if n is None:
            self._recover_input(s)
            s, n = self._walk_in(self._goto_boss())
            if n is None:
                raise RuntimeError("reset: hero still not past x %.0f after a new training game: %s" % (WALK_PAST_X, s))
        self.walk_frames = n
        r = self._act([dict(down=[], frames=OBS_FRAMES)])
        self.deaths = r["deaths"]
        self.player_hp, self.boss_hp = r["hero"]["life"], r["boss"]["life"]
        self.record_max_hp()
        self.state = self._frames(r)
        self.n_resets += 1
        self.reset_s += time.time() - t0

    def record_max_hp(self):
        # the game's own max HP; the boss's varies per spawn (~205k-247k)
        self.player_max_hp = max(self.player_hp, 1)
        self.boss_max_hp = max(self.boss_hp, 1)
        self.boss_start_frac = 1.0

    def start_from_boss_frac(self, frac):
        raise NotImplementedError("the enrage curriculum is not implemented in the mod env")

    @property
    def capture_interrupted(self):
        return False

    @property
    def boss_frac(self):
        return self.boss_hp / self.boss_max_hp

    @property
    def player_frac(self):
        return self.player_hp / self.player_max_hp

    @staticmethod
    def segments(move, action):
        """lib/Actions.py's key timeline as (keys held, frames) segments, STEP_FRAMES in all.
        move: 0 left, 1 right, 2 none. action: 0 attack, 1 shield, 2 roll, 3 jump, 4 nothing."""
        arrows = [LEFT] if move == 0 else [RIGHT] if move == 1 else []
        if action == 0:     # Attack: Nothing(); 1 down; release; Nothing()
            during, after = [NUM_1], []
        elif action == 1:   # Shield: Nothing(); 2 down; release (arrows stay released)
            during, after = [NUM_2], []
        elif action == 2:   # Roll: shift down with the arrow still held; release shift
            during, after = arrows + [SHIFT], arrows
        elif action == 3:   # Jump: up down with the arrow held; release; Nothing()
            during, after = arrows + [UP], []
        else:               # Nothing_action: keep the arrow held
            during, after = arrows, arrows
        rest = STEP_FRAMES - MOVE_FRAMES - ACTION_FRAMES
        return [dict(down=arrows, frames=MOVE_FRAMES), dict(down=during, frames=ACTION_FRAMES),
                dict(down=after, frames=rest)]

    def step(self, move, action):
        from ablation_common import StepResult, race_reward
        prev_state, prev_php, prev_bhp = self.state, self.player_hp, self.boss_hp
        self._keep_window()   # a few us when nothing changed
        t0 = time.perf_counter()
        r = self._act(self.segments(move, action))
        t1 = time.perf_counter()
        new_state = self._frames(r)
        t2 = time.perf_counter()
        died = r["deaths"] != self.deaths
        boss = r["boss"]
        won = not died and (boss is None or boss["life"] <= 0)
        new_php = 1 if died else r["hero"]["life"]          # the old env read a dead player as 1 HP
        new_bhp = prev_bhp if (died or boss is None) else max(boss["life"], 0)
        if won:
            new_bhp = 0
        done = died or won
        reward, misread = race_reward(prev_php, new_php, prev_bhp, new_bhp, self.player_max_hp, self.boss_max_hp,
                                      died=died, won=won, lam=self.reward_lambda, win_bonus=self.reward_win_bonus)
        if misread:   # can't misread here; a huge jump would be a real one-step change: keep counting it
            self.n_reward_misreads += 1
        damage = max(0, prev_php - new_php)
        self.state, self.player_hp, self.boss_hp = new_state, new_php, new_bhp
        return StepResult(reward, bool(done), won, prev_state, new_state, prev_php, new_php,
                          prev_bhp, new_bhp, damage, t1 - t0, t2 - t1, self.boss_max_hp, False)

    def force_end_episode(self, timeout=None):
        """Truncated / quit episodes: nothing to clean up, the next reset reloads the room."""
        self.bridge.call(cmd="release")
        return True
