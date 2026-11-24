"""Figures and a results table for the paper ablation (runs_paper/, RUN_paper.bat step 2).

    python plot_paper.py                         # runs_paper -> results/
    python plot_paper.py --root runs_paper --out results

Inputs per run dir <root>/<config>/seed<k>/:
    episodes.csv    training episodes (epsilon-greedy)
    eval.csv        20 greedy episodes with final.pt   (written by evaluate.py)
    eval_best.csv   20 greedy episodes with best.pt    (evaluate.py --tag best)
    DONE            training reached the step budget
Random baseline: --random (default runs_tune/random_3x/seed0/eval.csv, 20 episodes, no training).

Only finished seeds (DONE) enter the curves and the table; unfinished ones are listed as such.

Outputs in --out:
    eval_winrate.png      greedy eval win rate per seed, final.pt and best.pt, mean bar
    eval_boss_hp.png      boss HP left at the end of every eval episode (0 = win)
    train_curves.png      training win rate / boss HP left vs env steps (rolling 50 episodes)
    README.md             per-config table (mean over seeds, per-seed values) + the figures
"""
import argparse
import csv
import glob
import os
import warnings

import numpy as np

CONFIGS = ["dqn", "double", "double_per", "double_per_dueling"]
LABEL = {"dqn": "DQN", "double": "Double", "double_per": "Double+PER",
         "double_per_dueling": "Double+PER+Dueling"}
TICK = {"dqn": "DQN", "double": "Double", "double_per": "Double\n+PER",
        "double_per_dueling": "Double\n+PER+Dueling"}
# categorical slots 1-4 in fixed order (dataviz reference palette, light mode)
COLOR = {"dqn": "#2a78d6", "double": "#eb6834", "double_per": "#1baf7a",
         "double_per_dueling": "#eda100"}
RANDOM_COLOR = "#8a8a85"
INK, INK2, GRID = "#1f1f1e", "#5f5e58", "#e4e3de"


def read(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def load(root):
    data = {}  # config -> seed -> dict
    for cfg in CONFIGS:
        for d in sorted(glob.glob(os.path.join(root, cfg, "seed*"))):
            seed = int(os.path.basename(d)[4:])
            data.setdefault(cfg, {})[seed] = {
                "dir": d,
                "done": os.path.exists(os.path.join(d, "DONE")),
                "train": read(os.path.join(d, "episodes.csv")),
                "final": read(os.path.join(d, "eval.csv")),
                "best": read(os.path.join(d, "eval_best.csv")),
            }
    return data


def wins(rows):
    return sum(int(fnum(r["win"]) == 1) for r in rows)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_eval_winrate(data, random_rows, out, plt):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    rnd = wins(random_rows) / max(len(random_rows), 1) * 100 if random_rows else None
    for ax, tag, title in ((axes[0], "final", "Final checkpoint (150k steps)"),
                           (axes[1], "best", "Best checkpoint (best training window)")):
        style(ax)
        ticks = []
        for i, cfg in enumerate(CONFIGS):
            seeds = {s: v for s, v in data.get(cfg, {}).items() if v["done"] and v[tag]}
            vals = [wins(v[tag]) / len(v[tag]) * 100 for v in seeds.values()]
            ticks.append(TICK[cfg] + (f"\nmean {np.mean(vals):.0f}%" if vals else ""))
            if vals:
                m = float(np.mean(vals))
                ax.bar(i, m, width=0.6, color=COLOR[cfg], alpha=0.35, zorder=1)
                xs = i + np.linspace(-0.12, 0.12, len(vals)) if len(vals) > 1 else [i]
                ax.scatter(xs, vals, s=46, color=COLOR[cfg], edgecolor="white", lw=1.5, zorder=3)
                for x, (s, v) in zip(xs, zip(seeds, vals)):
                    ax.text(x + 0.07, v, f"s{s}", fontsize=7, color=INK2, va="center")
        if rnd is not None:
            ax.axhline(rnd, color=RANDOM_COLOR, lw=1.5, ls="--", zorder=2)
            ax.text(len(CONFIGS) - 0.5, rnd + 1.5, f"random {rnd:.0f}%", ha="right", va="bottom",
                    fontsize=8, color=INK2)
        ax.set_xticks(range(len(CONFIGS)))
        ax.set_xticklabels(ticks, fontsize=9, color=INK)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_ylim(-3, 110)
    axes[0].set_ylabel("Eval win rate (%) — 20 greedy fights per seed", fontsize=9, color=INK2)
    fig.suptitle("Greedy evaluation vs The Concierge: bar = mean over seeds, dots = seeds",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "eval_winrate.png"), dpi=150)
    plt.close(fig)


def fig_eval_boss_hp(data, random_rows, out, plt):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    groups = [("random", random_rows)] if random_rows else []
    for ax, tag, title in ((axes[0], "final", "Final checkpoint"), (axes[1], "best", "Best checkpoint")):
        style(ax)
        cols = groups + [(cfg, [r for v in data.get(cfg, {}).values() if v["done"] for r in v[tag]])
                         for cfg in CONFIGS]
        rng = np.random.default_rng(0)
        for i, (name, rows) in enumerate(cols):
            ys = [fnum(r["boss_hp_frac_end"]) * 100 if int(fnum(r["win"])) != 1 else 0.0 for r in rows]
            if not ys:
                continue
            c = RANDOM_COLOR if name == "random" else COLOR[name]
            xs = i + rng.uniform(-0.22, 0.22, len(ys))
            ax.scatter(xs, ys, s=12, color=c, alpha=0.75, lw=0, zorder=3)
            med = float(np.median(ys))
            ax.plot([i - 0.3, i + 0.3], [med, med], color=INK, lw=2, zorder=4)
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(["Random" if n == "random" else LABEL[n] for n, _ in cols],
                           fontsize=8, color=INK, rotation=15)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
    axes[0].set_ylabel("Boss HP left at episode end (%), 0 = win", fontsize=9, color=INK2)
    fig.suptitle("Boss HP left in each eval episode (all seeds pooled; black line = median)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "eval_boss_hp.png"), dpi=150)
    plt.close(fig)


def rolling_on_grid(rows, key, grid, window=50):
    steps = np.array([fnum(r["global_step"]) for r in rows])
    if key == "boss_left":
        vals = np.array([0.0 if int(fnum(r["win"])) == 1 else fnum(r["boss_hp_frac_end"]) * 100 for r in rows])
    else:
        vals = np.array([fnum(r["win"]) * 100 for r in rows])
    if len(vals) < window:
        return None
    roll = np.convolve(vals, np.ones(window) / window, mode="valid")
    st = steps[window - 1:]
    y = np.interp(grid, st, roll, left=np.nan, right=np.nan)
    return y


def fig_train(data, out, plt):
    grid = np.linspace(0, 150000, 301)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key, ylabel in ((axes[0], "win", "Training win rate (%)"),
                            (axes[1], "boss_left", "Boss HP left at episode end (%)")):
        style(ax)
        for cfg in CONFIGS:
            ys = []
            for v in data.get(cfg, {}).values():
                if not v["done"]:
                    continue
                y = rolling_on_grid(v["train"], key, grid)
                if y is not None:
                    ax.plot(grid / 1000, y, color=COLOR[cfg], lw=0.8, alpha=0.3)
                    ys.append(y)
            if ys:
                with np.errstate(all="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    m = np.nanmean(np.vstack(ys), axis=0)
                n = len(ys)
                ax.plot(grid / 1000, m, color=COLOR[cfg], lw=2, label=f"{LABEL[cfg]} (n={n})")
        ax.set_xlabel("Env steps (k)", fontsize=9, color=INK2)
        ax.set_ylabel(ylabel, fontsize=9, color=INK2)
        ax.set_xlim(0, 150)
    axes[0].set_ylim(-2, 102)
    axes[1].set_ylim(-2, 102)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Training (epsilon-greedy), rolling mean of 50 episodes; thick = mean over seeds, thin = seeds",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "train_curves.png"), dpi=150)
    plt.close(fig)


def mean_sd(vals):
    if not vals:
        return "–"
    if len(vals) == 1:
        return f"{vals[0]:.0f}"
    return f"{np.mean(vals):.0f} ± {np.std(vals, ddof=1):.0f}"


def write_table(data, random_rows, out, root, random_path):
    lines = [f"# Ablation results ({root})", "",
             "Setting: 3x game speed, 150k env steps, race reward (lambda 0.25, win bonus 50), "
             "replay capacity 30000, train every 2 steps, no enrage curriculum. "
             "Eval = 20 greedy full fights per seed and checkpoint.", "",
             "| Config | Seeds done | Final win % (mean ± sd) | Best win % (mean ± sd) | Final wins per seed | Best wins per seed | Median win time final (s) |",
             "|---|---|---|---|---|---|---|"]
    if random_rows:
        w = wins(random_rows)
        lines.append(f"| Random | – | {w / len(random_rows) * 100:.0f} | – | {w}/{len(random_rows)} | – | – |")
    status = []
    for cfg in CONFIGS:
        seeds = data.get(cfg, {})
        done = {s: v for s, v in sorted(seeds.items()) if v["done"] and v["final"]}
        fin = [wins(v["final"]) / len(v["final"]) * 100 for v in done.values()]
        bst = [wins(v["best"]) / len(v["best"]) * 100 for v in done.values() if v["best"]]
        fps = ", ".join(f"s{s}: {wins(v['final'])}/{len(v['final'])}" for s, v in done.items())
        bps = ", ".join(f"s{s}: {wins(v['best'])}/{len(v['best'])}" for s, v in done.items() if v["best"])
        durs = [fnum(r["duration_s"]) for v in done.values() for r in v["final"] if int(fnum(r["win"])) == 1]
        med = f"{np.median(durs):.0f}" if durs else "–"
        lines.append(f"| {LABEL[cfg]} | {len(done)} | {mean_sd(fin)} | {mean_sd(bst)} | {fps} | {bps} | {med} |")
        for s, v in sorted(seeds.items()):
            if not v["done"]:
                last = v["train"][-1]["global_step"] if v["train"] else 0
                status.append(f"- {LABEL[cfg]} seed {s}: training not finished ({int(fnum(last)) / 1000:.1f}k / 150k steps), not in the table")
    if status:
        lines += ["", "Unfinished runs:", ""] + status
    lines += ["", "Win time is wall-clock seconds at 3x game speed.", "",
              "## Greedy eval win rate", "", "![eval win rate](eval_winrate.png)", "",
              "## Boss HP left per eval episode", "", "![eval boss hp](eval_boss_hp.png)", "",
              "## Training curves", "", "![training curves](train_curves.png)", "",
              "Regenerate: `python plot_paper.py --root %s --random %s --out %s`" % (
                  root.replace(os.sep, "/"), random_path.replace(os.sep, "/"), out.replace(os.sep, "/")), ""]
    with open(os.path.join(out, "README.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="runs_paper")
    p.add_argument("--random", default=os.path.join("runs_tune", "random_3x", "seed0", "eval.csv"))
    p.add_argument("--out", default="results")
    a = p.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"

    os.makedirs(a.out, exist_ok=True)
    data = load(a.root)
    random_rows = read(a.random)
    fig_eval_winrate(data, random_rows, a.out, plt)
    fig_eval_boss_hp(data, random_rows, a.out, plt)
    fig_train(data, a.out, plt)
    print(write_table(data, random_rows, a.out, a.root, a.random))


if __name__ == "__main__":
    main()
