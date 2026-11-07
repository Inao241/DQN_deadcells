"""Fake Dead Cells for smoke tests (no game, screen capture, keyboard or memory reading).

Same idea as selftest.py's fake (and the same module names, so ablation_common.GameSession
runs unchanged on top of it): `install()` replaces lib.GetScreen / Actions / GetHp / env /
keyboard / pygetwindow / speedhack with tiny fakes and makes time.sleep a no-op.
The frames are random noise, so nothing can be learned from them; the smoke test only
checks that every algorithm runs, keeps the budget and writes correct logs.
"""
import importlib.util
import os
import random
import sys
import time
import types

import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BOSS_MAX, PLAYER_MAX = 234930, 15482


class FakeGame:
    def __init__(self, seed=0, glitch_prob=0.02, boss_hit=(3000, 6000), hit_prob=0.08):
        self.rng = random.Random(seed)
        self.glitch_prob, self.boss_hit, self.hit_prob = glitch_prob, boss_hit, hit_prob
        self.reset()

    def reset(self):
        self.php, self.bhp = PLAYER_MAX, BOSS_MAX
        self.kill_pending = False
        self.glitch_reads = 1 if self.rng.random() < self.glitch_prob else 0

    def boss_hp(self):
        if self.glitch_reads > 0:
            return 1
        if self.php <= 1 or self.kill_pending:
            return 0
        return self.bhp

    def step(self, move, action):
        if action == 0 and self.rng.random() < 0.5:
            self.bhp -= self.rng.randint(*self.boss_hit)
        if self.rng.random() < self.hit_prob and not (action in (1, 2) and self.rng.random() < 0.5):
            self.php -= self.rng.choice([1200, 2600, 4100])


GAME = None


def install(seed=0, device=None, **game_kw):
    global GAME
    GAME = FakeGame(seed, **game_kw)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device="cpu").manual_seed(seed)

    lib = types.ModuleType("lib")
    GetScreen = types.ModuleType("lib.GetScreen")

    class _Screen:
        def __init__(self):
            self.n_lost, self.on_lost = 0, None

        def grab(self):
            return torch.randint(0, 256, (4, 128, 128), generator=gen).float().div(255).to(device)
    GetScreen.GetScreen = _Screen

    Actions = types.ModuleType("lib.Actions")
    for n in ("Nothing", "Move_Left", "Move_Right", "Attack", "Jump", "Roll", "Shield"):
        setattr(Actions, n, lambda: None)

    GetHp = types.ModuleType("lib.GetHp")

    class _Hp:
        def get_self_hp(self):
            if GAME.kill_pending:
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
            if GAME.glitch_reads > 0:
                GAME.glitch_reads -= 1
            if p > 1 and b <= 1:
                return 100, True, p, b, 0, 0
            if p <= 1:
                return -10, True, p, b, 0, 0
            return 0.0, False, p, b, pre_p - p, pre_b - b
    env.env = _Env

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
    sh.set_speed = lambda v, pid=None: None
    sys.modules["speedhack"] = sh
    time.sleep = lambda s: None
    return GAME
