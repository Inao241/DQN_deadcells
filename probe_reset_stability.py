"""
probe_reset_stability.py - is the shortened 3x reset reliable? Runs the real GameSession.reset()
(the code training uses) many times in a row, on the real game. No training.

Each cycle kills the player (HP 2, boss hit), resets, and checks the HP read after the reset.
PASS = no recovery walk, no extended walk, HP in range every time. Start position can't be read from
memory: look at sheet.png (the first frame after every entry) and at prev_hit, the time from the entry to
the boss's first hit (0.5-0.7 s with the player where they should be, 1.3-1.5 s in cut-short walks).

Results: test_logs/TEST10_result.txt, test_logs/reset_stability/sheet.png.

--lose-r (TEST11) tests the recovery: the reset's R presses are dropped on purpose (the respawned player
presses R to open the gate, walks right, presses R to enter the Concierge door). PASS = the boss room is
still reached within the retries, otherwise the run stops with a game error. Results:
test_logs/TEST11_result.txt, test_logs/reset_stability_lose_r/sheet.png (same start position as TEST10?).
"""
import argparse
import os
import time

import probe_reset_timing as P

OUT_DIR = os.path.join("test_logs", "reset_stability")
SHEET_COLS, THUMB = 8, (240, 135)
LOST_R = ((1,), (0,), (0, 1))  # --lose-r: only the door press, only the gate press, both


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def run(session, guard, n, check_quit, log=print, save_frame=None, lose_r=None, name="TEST10"):
    """lose_r(presses): those R presses of the next reset (0 = opens the gate, 1 = enters the door) don't
    reach the game; cycles go through LOST_R. How many retries that takes depends on what was lost."""
    tl = P.Timeline(session, None, check_quit)
    session.reset()
    log("cycle reset_s prev_hit recovery extended problem")
    resets, hits, n_rec, n_ext, n_bad = [], [], 0, 0, 0
    t_entered = time.time()
    for k in range(1, n + 1):
        t_death = P.kill(session, tl, k)
        hits.append(t_death - t_entered)
        rec0, ext0, t0 = session.n_reset_recoveries, session.n_walk_extended, time.time()
        if lose_r:
            lose_r(LOST_R[(k - 1) % len(LOST_R)])
        session.reset()
        resets.append(time.time() - t0)
        rec, ext = session.n_reset_recoveries - rec0, session.n_walk_extended - ext0
        problem = guard.reset_problem(session.player_max_hp, session.boss_max_hp)
        n_rec += rec
        n_ext += ext
        n_bad += bool(problem)
        log("%5d %7.2f %8.1f %8d %8d %s" % (k, resets[-1], hits[-1], rec, ext, problem or ""))
        if save_frame:
            save_frame(session, k)
        t_entered = time.time()
    ok = (lose_r or not n_rec) and not (n_ext or n_bad)
    log("%d resets: mean %.2f s, min %.2f, max %.2f; prev_hit mean %.1f s, max %.1f"
        % (n, mean(resets), min(resets), max(resets), mean(hits), max(hits)))
    log("recoveries %d, extended walks %d, HP problems %d" % (n_rec, n_ext, n_bad))
    log("%s %s" % (name, "PASSED" if ok else "FAILED"))
    session.force_end_episode()  # leave the game in the normal state after a death
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cycles", type=int, default=50)
    p.add_argument("--game-speed", type=float, default=3)
    p.add_argument("--expect-player-hp", type=int, default=15482)
    p.add_argument("--lose-r", action="store_true", help="test the recovery: drop R presses on purpose")
    args = p.parse_args()
    import cv2
    import numpy as np
    import ablation_common as C
    from lib import env as env_module
    name = "TEST11" if args.lose_r else "TEST10"
    out_dir = OUT_DIR + "_lose_r" if args.lose_r else OUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    out = open(os.path.join("test_logs", name + "_result.txt"), "w", encoding="utf-8")
    lost, n_r, real_press = (), [2], env_module.PressKey

    def press(key):
        if key == env_module.R:
            n_r[0] += 1
            if n_r[0] - 1 in lost:
                return
        real_press(key)

    def lose_r(presses):
        nonlocal lost
        lost = presses
        n_r[0] = 0

    if args.lose_r:
        env_module.PressKey = press

    def log(s):
        print(s)
        out.write(s + "\n")
        out.flush()

    thumbs = []

    def save_frame(session, k):
        img = cv2.resize(session.screen._frame()[:, :, :3], THUMB)
        cv2.putText(img, str(k), (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        thumbs.append(img)

    def write_sheet():
        if not thumbs:
            return
        blank = np.zeros_like(thumbs[0])
        rows = [thumbs[i:i + SHEET_COLS] for i in range(0, len(thumbs), SHEET_COLS)]
        rows = [np.hstack(r + [blank] * (SHEET_COLS - len(r))) for r in rows]
        cv2.imwrite(os.path.join(out_dir, "sheet.png"), np.vstack(rows))

    session = C.GameSession(game_speed=args.game_speed)
    guard = C.RunGuard(expect_player_hp=args.expect_player_hp)
    code = 3
    try:
        passed = run(session, guard, args.cycles, C.check_pause_or_quit, log, save_frame,
                     lose_r if args.lose_r else None, name)
        code = 0 if passed else 1
    except P.Quit:
        log("stopped with q")
        code = 2
        session.Actions.Nothing()
        if session.hp.get_self_hp() > 1:
            session.force_end_episode()
    except RuntimeError as e:
        log("GAME ERROR: %s" % e)
    finally:
        session.Actions.Nothing()
        write_sheet()
    return code


if __name__ == "__main__":
    code = main()
    import ablation_common as _C
    _C.hard_exit(code)
