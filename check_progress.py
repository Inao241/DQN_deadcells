"""Quick look at a training run while it is still running (reads episodes.csv only).

    python check_progress.py runs\\double_per_dueling\\seed0
    python check_progress.py runs\\double_per_dueling\\seed0 runs\\double_per\\seed0 --group 10

Prints one row per group of episodes: boss HP left (fraction, lower = better), return,
episode length, and how often each action was chosen. Below it, the same config's
seed-0 curve with the OLD reward ("orig", runs deleted 2026-10-31) for comparison, and a
few rough warning signs that the reward may need changing.
Safe to run in a second window while training: it only reads files.
"""
import argparse
import csv
import json
import os

ACTS = ["attack", "shield", "roll", "jump", "none"]
# Old reward ("orig"), seed 0, mean boss_hp_frac_end per 20 episodes (from HANDOFF.md, section 5).
# about 650 steps per episode, so 20 episodes ~ 13k steps. None = not recorded.
OLD_REWARD_SEED0 = {
    (0, 0, 0): [0.976, 0.977, 0.970, 0.957, 0.820, 0.557],          # dqn
    (1, 0, 0): [0.973, 0.946, 0.927, 0.832, 0.460, 0.215],          # double
    (1, 1, 0): [0.973, 0.954, 0.917, 0.837, 0.736, 0.466, 0.258],   # double_per
    (1, 1, 1): [None, None, 0.926, 0.731, 0.506, 0.623],            # double_per_dueling
}
RANDOM_BOSS_FRAC = 0.963  # random agent, 20 eval episodes


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def show_enrage(enr, group):
    """Enrage-curriculum episodes: start HP, how much of the boss they took, wins, hit rate."""
    print("enrage-start episodes (curriculum): %d   [start = boss HP fraction at the start]" % len(enr))
    print("%-9s %7s | %6s %9s %6s | %5s %9s | %s" % ("episodes", "step", "start", "boss left", "min", "len",
                                                    "hits/step", "wins"))
    for i in range(0, len(enr), group):
        g = enr[i:i + group]
        fin = [r for r in g if r["outcome"] in ("win", "loss")]
        frac = [num(r["boss_hp_frac_end"]) for r in fin]
        steps = sum(num(r["steps"]) for r in g)
        print("%3d-%-5d %7s | %6.3f %9.3f %6.3f | %5.0f %9.3f | %d/%d" % (
            int(g[0]["episode"]), int(g[-1]["episode"]), g[-1]["global_step"],
            sum(num(r["boss_start_frac"]) for r in g) / len(g),
            sum(frac) / len(frac) if frac else float("nan"), min(frac) if frac else float("nan"),
            steps / len(g), sum(num(r["n_hits"]) for r in g) / max(steps, 1),
            sum(r["outcome"] == "win" for r in g), len(fin)))


def show(run_dir, group):
    path = os.path.join(run_dir, "episodes.csv")
    if not os.path.exists(path):
        print("%s: no episodes.csv yet" % run_dir)
        return
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    cfg = {}
    if os.path.exists(os.path.join(run_dir, "config.json")):
        with open(os.path.join(run_dir, "config.json")) as f:
            cfg = json.load(f)
    key = tuple(int(cfg.get(k, 0)) for k in ("double", "per", "dueling"))
    print("=" * 100)
    print("%s   reward=%s lambda=%s win_bonus=%s   %d episodes, global step %s"
          % (run_dir, cfg.get("reward", "orig?"), cfg.get("reward_lambda", "-"), cfg.get("reward_win_bonus", "-"),
             len(rows), rows[-1]["global_step"] if rows else 0))
    if not rows:
        return
    enr = [r for r in rows if num(r.get("boss_start_frac") or 1) < 0.999]
    if enr:  # enrage curriculum: these start at ~31% boss HP; the table below is full fights only
        rows = [r for r in rows if num(r.get("boss_start_frac") or 1) >= 0.999]
        show_enrage(enr, group)
        print("full fights only:")
        if not rows:
            return
    print("%-9s %7s %5s | %9s %6s | %7s %5s | %s | %s" % (
        "episodes", "step", "eps", "boss left", "min", "return", "len", "  ".join("%6s" % a for a in ACTS),
        "wins/other"))
    groups = [rows[i:i + group] for i in range(0, len(rows), group)]
    for gi, g in enumerate(groups):
        frac = [num(r["boss_hp_frac_end"]) for r in g if r["outcome"] in ("win", "loss")]
        acts = [sum(num(r["act_" + a]) for r in g) for a in ACTS]
        tot = max(sum(acts), 1)
        wins = sum(r["outcome"] == "win" for r in g)
        other = sum(r["outcome"] not in ("win", "loss") for r in g)
        print("%3d-%-5d %7s %5.2f | %9.3f %6.3f | %7.1f %5.0f | %s | %d/%d" % (
            int(g[0]["episode"]), int(g[-1]["episode"]), g[-1]["global_step"], num(g[-1]["epsilon"]),
            (sum(frac) / len(frac) if frac else float("nan")), min(frac) if frac else float("nan"),
            sum(num(r["return"]) for r in g) / len(g), sum(num(r["steps"]) for r in g) / len(g),
            "  ".join("%5.1f%%" % (100 * a / tot) for a in acts), wins, other))
    old = OLD_REWARD_SEED0.get(key)
    if old and group == 20:
        print("old reward, same config, seed 0 (per 20 episodes): " +
              " -> ".join("?" if v is None else "%.3f" % v for v in old) + "   (random agent %.3f)" % RANDOM_BOSS_FRAC)

    # rough warning signs, judged on the last group (only once exploration is mostly off)
    last = groups[-1]
    step = int(last[-1]["global_step"])
    eps = num(last[-1]["epsilon"])
    acts = [sum(num(r["act_" + a]) for r in last) for a in ACTS]
    tot = max(sum(acts), 1)
    att, dodge = acts[0] / tot, (acts[1] + acts[2]) / tot
    frac = [num(r["boss_hp_frac_end"]) for r in last if r["outcome"] in ("win", "loss")]
    mean_frac = (sum(frac) / len(frac) if frac else float("nan"))
    warn = []
    if eps < 0.1 and att < 0.10:
        warn.append("attack is only %.0f%% of actions (shield+roll %.0f%%): looks like the 'only dodge' collapse "
                    "(old double seed1/2 had attack 1-2%%). The player-HP term may be too strong (lower lambda?)"
                    % (100 * att, 100 * dodge))
    if step >= 40000 and frac and mean_frac > 0.90:
        warn.append("at %dk steps the boss still has %.0f%% HP left on average (old reward: ~0.83-0.93 at ~40k, "
                    "falling fast after): not learning to deal damage yet" % (step // 1000, 100 * mean_frac))
    if step >= 60000 and frac and mean_frac > 0.75:
        warn.append("at %dk steps boss left %.2f; every old-reward seed-0 run was below ~0.75 by ~60k" % (step // 1000, mean_frac))
    if eps >= 0.1:
        print("(epsilon %.2f: still mostly exploring, too early to judge the reward)" % eps)
    for w in warn:
        print("WARNING: " + w)
    if eps < 0.1 and not warn:
        print("no warning signs so far")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--group", type=int, default=20, help="episodes per row")
    args = p.parse_args()
    for d in args.run_dirs:
        show(d, args.group)


if __name__ == "__main__":
    main()
