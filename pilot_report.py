"""Compare short pilot runs at different game speeds (e.g. the 5x pilot vs the 2x pilot).

    python pilot_report.py runs_pilot\\speed5_3000 runs_pilot\\pilot3000

Everything is also converted to GAME time (real time x game speed), because that is what
should stay the same when only the speed changes. With an (almost) random policy:
  - boss damage and hits taken per game minute should be about the same at both speeds;
    much less boss damage at the higher speed = key presses get lost (key hold too short)
  - reset_recoveries > 0 = the reset did not reach the boss room even with the extra walk
  - walk_extended = how many resets needed extra walking because the level load was slow
"""
import csv
import json
import os
import sys


def load(run):
    cfg = json.load(open(os.path.join(run, "config.json")))
    sm = {}
    for fn in ("summary.json", "DONE"):
        if os.path.exists(os.path.join(run, fn)):
            sm = json.load(open(os.path.join(run, fn)))
            break
    rows = list(csv.DictReader(open(os.path.join(run, "episodes.csv"))))
    return cfg, sm, rows


def report(run):
    cfg, sm, rows = load(run)
    speed = float(cfg.get("game_speed") or 2.0)
    rows = [r for r in rows if r["outcome"] in ("win", "loss")]
    if not rows:
        print("%s: no finished win/loss episodes" % run)
        return None
    n = len(rows)
    steps = sum(int(r["steps"]) for r in rows)
    real_s = sum(float(r["duration_s"]) for r in rows)
    w = lambda k: sum(float(r[k]) * int(r["steps"]) for r in rows) / steps  # step-weighted mean
    step_ms, env_ms, cap_ms = w("mean_step_ms"), w("mean_env_ms"), w("mean_capture_ms")
    game_min = real_s * speed / 60
    dealt = sum(1 - float(r["boss_hp_frac_end"]) for r in rows)
    hits = sum(int(r["n_hits"]) for r in rows)
    wall = sm.get("wall_time_h")
    reset_s = sm.get("mean_reset_s")
    if reset_s is None and wall:  # older runs: whatever is not inside an episode
        reset_s = (wall * 3600 - real_s) / n
    out = dict(run=run, speed=speed, episodes=n, steps=steps, step_ms=step_ms, env_ms=env_ms, capture_ms=cap_ms,
               game_ms_per_step=step_ms * speed, steps_per_ep=steps / n, game_s_per_ep=real_s * speed / n,
               boss_dealt_per_game_min=dealt / game_min, hits_per_game_min=hits / game_min,
               reset_s=reset_s, recoveries=sm.get("reset_recoveries"), wall_h=wall,
               walk_extended=sm.get("walk_extended"), walk_extra_s=sm.get("walk_extra_s"),
               h_per_80k=(wall / sm["global_step"] * 80000) if wall and sm.get("global_step") else None)
    print("\n== %s  (%.0fx, reward %s, eps %.2f -> %.2f)" % (run, speed, cfg.get("reward", "orig"),
                                                            float(rows[0]["epsilon"]), float(rows[-1]["epsilon"])))
    print("  %d episodes, %d steps, outcomes: %s" % (n, steps, ", ".join(sorted({r["outcome"] for r in rows}))))
    print("  per step: %.1f ms real (env %.1f, capture %.1f) = %.0f ms GAME time" % (step_ms, env_ms, cap_ms, step_ms * speed))
    print("  per episode: %.0f steps, %.0f s GAME time; boss HP left %s"
          % (steps / n, real_s * speed / n, " ".join("%.3f" % float(r["boss_hp_frac_end"]) for r in rows)))
    print("  per GAME minute: boss HP dealt %.4f (fraction), hits taken %.1f" % (dealt / game_min, hits / game_min))
    print("  reset: %s s real each, recovery walks %s, walks extended %s (%s s extra in total)"
          % ("%.1f" % reset_s if reset_s is not None else "?",
             out["recoveries"] if out["recoveries"] is not None else "? (older run)",
             out["walk_extended"] if out["walk_extended"] is not None else "?",
             out["walk_extra_s"] if out["walk_extra_s"] is not None else "?"))
    if out["h_per_80k"]:
        print("  wall time %.3f h -> about %.1f h per 80k steps at this episode length" % (wall, out["h_per_80k"]))
    return out


def main(runs):
    res = [r for r in (report(x) for x in runs) if r]
    if len(res) >= 2:
        a, b = res[0], res[1]
        print("\n== %s vs %s" % (a["run"], b["run"]))
        print("  real ms per step %.1f vs %.1f; GAME ms per step %.0f vs %.0f"
              % (a["step_ms"], b["step_ms"], a["game_ms_per_step"], b["game_ms_per_step"]))
        ratio = a["boss_dealt_per_game_min"] / max(b["boss_dealt_per_game_min"], 1e-9)
        print("  boss damage per game minute: x%.2f" % ratio)
        if ratio < 0.6:
            print("  WARNING: much less boss damage per game minute - attack presses may be lost at %gx" % a["speed"])
    for r in res:
        if r["recoveries"]:
            print("WARNING: %s needed %s recovery walks - the reset did not reach the boss room"
                  % (r["run"], r["recoveries"]))
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    sys.exit(main(sys.argv[1:]))
