"""Learning curves and results tables from train.py's per-episode CSVs.

    python plot_results.py                                  # runs_baselines/*/seed*/episodes.csv
    python plot_results.py --roots runs_baselines other_dir --out analysis_baselines

Uses eval episodes only (is_eval = 1, greedy policy, full fights). Per seed, an eval point's
value is the mean over its K episodes; across seeds: mean and a 95 % t-interval
(mean +- t_{0.975, n-1} * sd / sqrt(n); no interval for a single seed).

Outputs in --out:
    eval_return.png / .pdf      eval return vs training env steps, one line per algorithm
    eval_winrate.png / .pdf     eval win rate vs training env steps
    results.md / results.tex    final eval (the last eval point = end of the budget)
    latency.md                  per-algorithm action latency (comparability check)
    curves.csv                  the plotted numbers (table view of the figures)
"""
import argparse
import csv
import glob
import math
import os
from collections import defaultdict

import numpy as np

ALGO_ORDER = ["random", "dqn", "rainbow", "btr", "ppo"]
ALGO_LABEL = {"random": "Random", "dqn": "DQN", "rainbow": "Ours (Double+PER+Dueling)", "btr": "BTR", "ppo": "PPO"}
# categorical palette, fixed order per algorithm (never cycled)
ALGO_COLOR = {"random": "#2a78d6", "dqn": "#eb6834", "rainbow": "#1baf7a", "btr": "#eda100", "ppo": "#e87ba4"}
ALGO_MARKER = {"random": "o", "dqn": "s", "rainbow": "D", "btr": "^", "ppo": "v"}


def t_crit(n):
    try:
        from scipy.stats import t
        return float(t.ppf(0.975, n - 1))
    except Exception:  # scipy missing: normal approximation
        return 1.96


def mean_ci(xs):
    xs = np.asarray([x for x in xs if x is not None and not math.isnan(x)], float)
    n = len(xs)
    if n == 0:
        return float("nan"), float("nan"), 0
    m = float(xs.mean())
    if n < 2:
        return m, float("nan"), n
    return m, t_crit(n) * float(xs.std(ddof=1)) / math.sqrt(n), n


def load(roots):
    rows = []
    for root in roots:
        for path in sorted(glob.glob(os.path.join(root, "*", "seed*", "episodes.csv"))):
            with open(path, newline="") as f:
                for r in csv.DictReader(f):
                    r["_path"] = path
                    rows.append(r)
    return rows


def per_seed_eval(rows):
    """{algo: {seed: {eval_point: dict(ret, win, dmg, n)}}}"""
    acc = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        if r.get("is_eval") != "1" or r.get("outcome") in ("glitch", "capture_lost"):
            continue
        acc[r["algo"]][int(r["seed"])][int(float(r["eval_point"]))].append(r)
    out = defaultdict(dict)
    for algo, seeds in acc.items():
        for seed, points in seeds.items():
            out[algo][seed] = {p: dict(ret=np.mean([float(x["episode_return"]) for x in eps]),
                                       win=np.mean([int(x["win"]) for x in eps]),
                                       dmg=np.mean([float(x["boss_damage_dealt"]) for x in eps]),
                                       n=len(eps)) for p, eps in points.items()}
    return out


def algos_in(data):
    return [a for a in ALGO_ORDER if a in data] + sorted(a for a in data if a not in ALGO_ORDER)


def curves(data):
    """{algo: [(point, mean, ci, n_seeds) ...]} for ret and win"""
    res = {}
    for algo in algos_in(data):
        seeds = data[algo]
        points = sorted({p for s in seeds.values() for p in s})
        res[algo] = {k: [(p,) + mean_ci([s[p][k] for s in seeds.values() if p in s]) for p in points]
                     for k in ("ret", "win")}
    return res


def plot(cur, key, ylabel, path_base):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.0, 4.2), dpi=150)
    x_max = max([p[0] for c in cur.values() for p in c[key]] or [0])
    for algo, c in cur.items():
        pts = c[key]
        x = np.array([p[0] for p in pts], float)
        m = np.array([p[1] for p in pts], float)
        ci = np.array([p[2] for p in pts], float)
        col = ALGO_COLOR.get(algo, "#777777")
        label = "%s (n=%d)" % (ALGO_LABEL.get(algo, algo), max(p[3] for p in pts))
        if len(pts) == 1 and x_max > 0:
            # one eval point (random: a policy that does not learn, final eval only) = a flat
            # reference level over the whole training axis
            x, m, ci = np.array([0.0, x_max]), np.repeat(m, 2), np.repeat(ci, 2)
            ax.plot(x, m, color=col, lw=1.6, ls="--", label=label + ", no training")
        else:
            ax.plot(x, m, color=col, lw=2, marker=ALGO_MARKER.get(algo, "o"), ms=4.5, label=label)
        ok = ~np.isnan(ci)
        if ok.any():
            lo, hi = m - ci, m + ci
            if key == "win":  # a rate's interval cannot leave [0, 1]
                lo, hi = np.clip(lo, 0, 1), np.clip(hi, 0, 1)
            ax.fill_between(x[ok], lo[ok], hi[ok], color=col, alpha=0.18, lw=0)
    ax.set_xlabel("training env steps")
    ax.set_ylabel(ylabel)
    ax.grid(True, color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)
    if key == "win":
        ax.set_ylim(-0.03, 1.03)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig("%s.%s" % (path_base, ext))
    plt.close(fig)


def final_table(data):
    rows = []
    for algo in algos_in(data):
        seeds = data[algo]
        finals = {s: pts[max(pts)] for s, pts in seeds.items() if pts}
        last = sorted({max(pts) for pts in seeds.values() if pts})
        ret = mean_ci([f["ret"] for f in finals.values()])
        win = mean_ci([f["win"] for f in finals.values()])
        dmg = mean_ci([f["dmg"] for f in finals.values()])
        rows.append(dict(algo=algo, seeds=len(finals), point=last, ret=ret, win=win, dmg=dmg,
                         eps=sum(f["n"] for f in finals.values())))
    return rows


def fmt(mc, pct=False, digits=1):
    m, ci, n = mc
    if math.isnan(m):
        return "-"
    k = 100.0 if pct else 1.0
    s = "%.*f" % (digits, m * k)
    if not math.isnan(ci):
        s += " ± %.*f" % (digits, ci * k)
    return s


def write_tables(rows, out):
    md = ["| Algorithm | Seeds | Final eval return | Win rate (%) | Boss HP removed (%) | Eval episodes |",
          "|---|---|---|---|---|---|"]
    for r in rows:
        md.append("| %s | %d | %s | %s | %s | %d |" % (ALGO_LABEL.get(r["algo"], r["algo"]), r["seeds"], fmt(r["ret"]),
                                                    fmt(r["win"], True), fmt(r["dmg"], True), r["eps"]))
    pts = sorted({p for r in rows for p in r["point"]})
    note = ("\nFinal eval point(s): %s training env steps. Mean ± 95%% t-interval over seeds; per seed the mean "
            "over that point's greedy eval episodes.\n" % ", ".join(str(p) for p in pts))
    with open(os.path.join(out, "results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n" + note)
    tex = [r"\begin{tabular}{lrrrr}", r"\toprule",
           r"Algorithm & Seeds & Eval return & Win rate (\%) & Boss HP removed (\%) \\", r"\midrule"]
    for r in rows:
        tex.append(r"%s & %d & %s & %s & %s \\" % (ALGO_LABEL.get(r["algo"], r["algo"]).replace("+", "{+}"), r["seeds"],
                                                  fmt(r["ret"]).replace("±", r"$\pm$"),
                                                  fmt(r["win"], True).replace("±", r"$\pm$"),
                                                  fmt(r["dmg"], True).replace("±", r"$\pm$")))
    tex += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(out, "results.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex) + "\n")
    return "\n".join(md) + note


def latency_table(rows_all, out):
    acc = defaultdict(lambda: dict(mean=[], mx=[]))
    for r in rows_all:
        if r.get("is_eval") == "0" and r.get("mean_action_latency"):
            acc[r["algo"]]["mean"].append(float(r["mean_action_latency"]))
            acc[r["algo"]]["mx"].append(float(r["max_action_latency"]))
    md = ["| Algorithm | Train episodes | Mean action latency (ms) | Median of per-episode max (ms) | Worst max (ms) |",
          "|---|---|---|---|---|"]
    for a in [x for x in ALGO_ORDER if x in acc] + sorted(x for x in acc if x not in ALGO_ORDER):
        v = acc[a]
        md.append("| %s | %d | %.2f | %.1f | %.1f |" % (ALGO_LABEL.get(a, a), len(v["mean"]), np.mean(v["mean"]),
                                                     np.median(v["mx"]), np.max(v["mx"])))
    with open(os.path.join(out, "latency.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    return "\n".join(md)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--roots", nargs="+", default=["runs_baselines"])
    p.add_argument("--out", default="analysis_baselines")
    a = p.parse_args(argv)
    rows = load(a.roots)
    if not rows:
        raise SystemExit("no episodes.csv under %s" % a.roots)
    os.makedirs(a.out, exist_ok=True)
    data = per_seed_eval(rows)
    cur = curves(data)
    plot(cur, "ret", "eval return (greedy)", os.path.join(a.out, "eval_return"))
    plot(cur, "win", "eval win rate", os.path.join(a.out, "eval_winrate"))
    with open(os.path.join(a.out, "curves.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["algo", "metric", "eval_point", "mean", "ci95", "n_seeds"])
        for algo, c in cur.items():
            for k, pts in c.items():
                for pt in pts:
                    w.writerow([algo, k] + [round(v, 5) if isinstance(v, float) else v for v in pt])
    print(write_tables(final_table(data), a.out))
    print(latency_table(rows, a.out))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
