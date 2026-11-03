"""
probe_reset_timing.py - how much of the reset's fixed waits (8 s death screen, 5 s level load in
lib/env.py) is really needed? Measures on the real game; changes nothing in lib/env.py.

First run (2026-11-01, 3x, s after death): the player HP is back at 0.77 s but the screen is still
going dark, and keys pressed before ~4.5 s are lost (0/6 cycles got in), so the HP is no signal.
Screen: dark 1-3.2, frozen 3.2-4.5, fades in until ~5. After the 2nd R (8.5 s) the boss HP can be
read 2.95 s later, with no walking at all, while the old wait goes on for 5 s.

Each cycle kills the player (HP 2, boss hit) and goes back into the boss room.
  baseline:    exactly the key sequence and waits of lib/env.py.
  death ladder: keys `margin` s after the screen comes back from dark instead of 8 s.
  load ladder:  with the smallest death margin that always worked, start the walk `margin` s after
                the boss HP can be read instead of 5 s after the 2nd R.
The walk is always the same 4 s of 2x time. A cycle that does not reach the level counts as FAIL
and goes back with the normal reset. prev_hit = how long the boss took to hit after the previous
entry: compare with the baseline, a much longer one means the walk was cut short.

Results: test_logs/TEST9_result.txt, test_logs/reset_timing/timeline.csv (all samples) and
cycle_<k>.png (the first frame after entering: compare where the player stands).
"""
import argparse
import csv
import os
import time

OUT_DIR = os.path.join("test_logs", "reset_timing")
N_BASELINE = 3
DEATH_WAIT_S, LOAD_WAIT_S, WALK_G, EXTRA_WALK_S = 8.0, 5.0, 4.0, 10.0   # lib/env.py at 2x time
DEATH_MARGINS = (1.5, 1.5, 1.0, 1.0, 0.5, 0.5, 0.0, 0.0)  # s after the screen is back
LOAD_MARGINS = (0.2, 0.2, 0.0, 0.0)                       # s after the boss HP can be read
SAFE_LOAD_MARGIN = 0.5    # used during the death ladder
DARK_BRIGHT, BACK_BRIGHT = 5.0, 20.0   # mean pixel: black screen 0.7, prison quarters 27-28
SCREEN_TIMEOUT_S, BOSS_TIMEOUT_S = 12.0, 8.0
KILL_TIMEOUT_S = 40.0
POLL_S = 0.02
BOSS_MIN_HP = 10000   # ablation_common.BOSS_HP_RANGE


class Quit(Exception):
    pass


class Timeline:
    """Samples HP and screen brightness whenever the sequence waits, into one csv."""

    def __init__(self, session, writer, check_quit):
        self.s, self.writer, self.check_quit = session, writer, check_quit
        self.cycle, self.t0 = 0, 0.0
        self.t_screen, self.t_boss, self.seen_dark = None, None, False

    def start(self, cycle, t0):
        self.cycle, self.t0 = cycle, t0
        self.t_screen, self.t_boss, self.seen_dark = None, None, False

    def now(self):
        return time.time() - self.t0

    def sample(self, stage):
        if self.check_quit():
            raise Quit
        php, bhp = self.s.hp.get_self_hp(), self.s.hp.get_boss_hp()
        if self.t_boss is None and bhp >= BOSS_MIN_HP:
            self.t_boss = self.now()
        try:
            img = self.s.screen.cam.grab(region=self.s.screen.region)  # None = no new frame
            bright = "" if img is None else round(float(img.mean()), 1)
        except Exception:
            bright = "err"
        if isinstance(bright, float):
            if bright < DARK_BRIGHT:
                self.seen_dark = True
            elif self.seen_dark and self.t_screen is None and bright >= BACK_BRIGHT:
                self.t_screen = self.now()
        if self.writer:
            self.writer.writerow((self.cycle, stage, round(self.now(), 3), php, bhp, bright))
        return php, bhp

    def wait(self, stage, seconds, until=None):
        """Sample for `seconds`, or until until(php, bhp). Returns True if `until` was met."""
        t_end = time.time() + seconds
        while time.time() < t_end:
            php, bhp = self.sample(stage)
            if until and until(php, bhp):
                return True
            time.sleep(POLL_S)
        return False


def kill(session, tl, cycle):
    """Drop the player to 2 HP and wait for a boss hit. Returns the time of death."""
    A = session.Actions
    A.Nothing()
    session.hp.set_self_hp(2)
    tl.start(cycle, time.time())
    if tl.wait("kill", KILL_TIMEOUT_S, lambda p, b: p <= 1):
        return time.time()
    print("  the boss did not hit within %.0f s: walking further in" % KILL_TIMEOUT_S)
    A.Move_Right()
    session.timing.gsleep(2)
    A.Nothing()
    session.hp.set_self_hp(2)
    if tl.wait("kill", KILL_TIMEOUT_S, lambda p, b: p <= 1):
        return time.time()
    raise RuntimeError("the boss never hit the player")


def press_door_keys(session, press_r):
    """lib/env.py between the death wait and the load wait: R while walking right, then R."""
    A, gsleep = session.Actions, session.timing.gsleep
    A.Move_Right()
    press_r(session)
    gsleep(0.5)
    A.Nothing()
    press_r(session)


def walk_in(session, tl):
    session.Actions.Move_Right()
    tl.wait("walk", WALK_G * session.timing.SCALE)
    session.Actions.Nothing()


def baseline_cycle(session, tl, press_r):
    A = session.Actions
    A.Nothing()
    tl.wait("death", DEATH_WAIT_S)
    press_door_keys(session, press_r)
    t_keys = tl.now()
    tl.wait("load", LOAD_WAIT_S)
    walk_in(session, tl)
    return t_keys, tl.t_boss is not None


def fast_cycle(session, tl, press_r, death_margin, load_margin):
    session.Actions.Nothing()
    tl.wait("death", SCREEN_TIMEOUT_S, lambda p, b: tl.t_screen is not None)
    if tl.t_screen is None:
        return None, False
    tl.wait("margin", death_margin)
    press_door_keys(session, press_r)
    t_keys = tl.now()
    if not tl.wait("load", BOSS_TIMEOUT_S, lambda p, b: b >= BOSS_MIN_HP):
        return t_keys, False
    tl.wait("load_margin", load_margin)
    walk_in(session, tl)
    return t_keys, True


def fmt(t):
    return "   -  " if t is None else "%6.2f" % t


def run(session, press_r, check_quit, log=print, writer=None, save_frame=None):
    tl = Timeline(session, writer, check_quit)
    session.reset()
    log("cycle kind             t_screen t_keys t_boss  total prev_hit result   (s after death)")
    results, cycle = [], 0
    t_entered = time.time()

    def one(kind, label, fn):
        nonlocal cycle, t_entered
        cycle += 1
        t_death = kill(session, tl, cycle)
        prev_hit = t_death - t_entered
        tl.start(cycle, t_death)
        t_keys, ok = fn()
        total = tl.now() if ok else None
        log("%5d %-18s %6s %6s %6s %6s %6.1f   %s" % (cycle, label, fmt(tl.t_screen), fmt(t_keys), fmt(tl.t_boss),
                                                     fmt(total), prev_hit, "ok" if ok else "FAIL"))
        results.append(dict(kind=kind, label=label, total=total, ok=ok))
        if ok and save_frame:
            save_frame(session, cycle)
        if not ok:
            session.reset()  # back to the boss room the normal way
        t_entered = time.time()

    for _ in range(N_BASELINE):
        one("baseline", "baseline", lambda: baseline_cycle(session, tl, press_r))
    worked = {}
    for m in DEATH_MARGINS:
        one("death", "screen+%.1f" % m, lambda: fast_cycle(session, tl, press_r, m, SAFE_LOAD_MARGIN))
        worked[m] = worked.get(m, True) and results[-1]["ok"]
    good = [m for m in worked if worked[m]]
    if good:
        best = min(good)
        log("smallest death margin that always worked: %.1f s" % best)
        for m in LOAD_MARGINS:
            one("load", "screen+%.1f boss+%.1f" % (best, m), lambda: fast_cycle(session, tl, press_r, best, m))
    else:
        log("no death margin always worked: no load ladder")
    summarize(results, log)
    session.force_end_episode()  # leave the game in the normal state after a death
    return results


def summarize(results, log):
    groups = {}
    for r in results:
        groups.setdefault(r["label"], []).append(r)
    for label, rs in groups.items():
        good = [r["total"] for r in rs if r["ok"]]
        log("%-22s %d/%d ok%s" % (label, len(good), len(rs), ", mean %.2f s" % (sum(good) / len(good)) if good else ""))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--game-speed", type=float, default=3)
    args = p.parse_args()
    import cv2
    import ablation_common as C
    from lib.SendKey import PressKey, ReleaseKey
    from lib.env import R
    os.makedirs(OUT_DIR, exist_ok=True)
    out = open(os.path.join("test_logs", "TEST9_result.txt"), "w", encoding="utf-8")
    f = open(os.path.join(OUT_DIR, "timeline.csv"), "w", newline="")
    writer = csv.writer(f)
    writer.writerow(("cycle", "stage", "t", "player_hp", "boss_hp", "brightness"))

    def log(s):
        print(s)
        out.write(s + "\n")
        out.flush()

    def press_r(session):
        PressKey(R)
        session.timing.gsleep(0.1)
        ReleaseKey(R)

    def save_frame(session, cycle):
        cv2.imwrite(os.path.join(OUT_DIR, "cycle_%d.png" % cycle), session.screen._frame())

    session = C.GameSession(game_speed=args.game_speed)
    code = 3
    try:
        run(session, press_r, C.check_pause_or_quit, log, writer, save_frame)
        code = 0
    except Quit:
        log("stopped with q")
        code = 2
        session.Actions.Nothing()
        if session.hp.get_self_hp() > 1:
            session.force_end_episode()
    except RuntimeError as e:
        log("GAME ERROR: %s" % e)
    finally:
        session.Actions.Nothing()
        f.close()
    return code


if __name__ == "__main__":
    code = main()
    import ablation_common as _C
    _C.hard_exit(code)
