"""Figures and tables for the paper ablation (runs_paper/, RUN_paper.bat step 2).

    python plot_paper.py                                        # runs_paper_180k (180k steps) -> results/
    python plot_paper.py --root runs_paper --max-steps 150000   # the 150k archive

Inputs per run dir <root>/<config>/seed<k>/:
    episodes.csv     training episodes (epsilon-greedy; epsilon is 0.02 from ~50k steps on)
    eval.csv         20 greedy episodes with final.pt          (evaluate.py)
    eval_best.csv    20 greedy episodes with best.pt           (evaluate.py --tag best)
    eval_s<k>k.csv   10 greedy episodes per policy snapshot    (runs trained since 2026-11-24)
    DONE             training reached the step budget
Random baseline: --random (default runs_tune/random_3x/seed0/eval.csv, 20 episodes, no training).
Only finished seeds (DONE) are used; unfinished ones are listed as such.

Scores (one number per seed, a win rate in %):
    late training   PRIMARY. Training win rate over the last 50k steps (--late-from, default
                    --max-steps - 50000: 130k-180k).
                    90-120 episodes per seed, an average over the whole late policy instead of one
                    checkpoint, and every run has it.
    final.pt        greedy eval of the last checkpoint (one snapshot: it can catch a drifting policy)
    best.pt         greedy eval of the checkpoint with the best 20-episode training return
    multi-ckpt      mean over checkpoints of their greedy eval win rate: the evaluated snapshots
                    (150k, 160k, 170k at 180k steps) and final.pt, equal weight per checkpoint.
                    Only runs with snapshots.
Aggregation over seeds (Agarwal et al. 2021, "Deep RL at the Edge of the Statistical Precipice"):
    IQM             interquartile mean = mean of the middle 50 % of the seeds (= the mean for n <= 3)
    95 % CI         stratified percentile bootstrap: resample seeds with replacement within each config
    P(X > Y)        probability of improvement: chance that a random seed of X beats a random seed
                    of Y (ties count 1/2), with a bootstrap CI. 0.5 = no difference.
With 2-4 seeds per config the bootstrap CIs are optimistic (a resample cannot be wider than the
seeds themselves); read them as descriptive.

Outputs in --out:
    summary.png       IQM + 95 % CI + seeds for each score
    improvement.png   P(X > Y) for the component steps and DQN vs the full agent (primary score)
    factorial.png     Double x PER interaction plot (only once dqn, dqn_per, double, double_per all have
                      finished seeds; README.md then also gets the main effects and the interaction)
    eval_boss_hp.png  boss HP left at the end of every eval episode (0 = win)
    train_curves.png  training win rate / boss HP left vs env steps (rolling 50 episodes)
    scores.csv        every per-seed score (table view of the figures)
    README.md         tables + the figures
With --baselines <runs root of run_baselines.py> (e.g. runs_baselines_mod), also:
    combined.png         baselines next to the ablation: primary score and final greedy eval (IQM + CI + seeds),
                         training curves of both groups
    baseline_scores.csv  per-seed baseline scores; README.md gets a baselines table
    python plot_paper.py --root runs_mod --random runs_mod/random/seed0/eval.csv --baselines runs_baselines_mod --out results_mod
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import warnings

import numpy as np

# dqn_per (2026-11-28): DQN + PER without Double, so dqn / dqn_per / double / double_per form a
# 2x2 Double x PER design (see factorial()). Configs without finished runs are left out of the figures.
CONFIGS = ["dqn", "dqn_per", "double", "double_per", "double_per_dueling"]
LABEL = {"dqn": "DQN", "dqn_per": "DQN+PER", "double": "Double", "double_per": "Double+PER",
         "double_per_dueling": "Double+PER+Dueling"}
TICK = {"dqn": "DQN", "dqn_per": "DQN\n+PER", "double": "Double", "double_per": "Double\n+PER",
        "double_per_dueling": "Double\n+PER+Dueling"}
# categorical slots 1-5 (dataviz reference palette, light mode); the first four keep their old colors
COLOR = {"dqn": "#2a78d6", "double": "#eb6834", "double_per": "#1baf7a",
         "double_per_dueling": "#eda100", "dqn_per": "#8a5cd1"}
RANDOM_COLOR = "#8a8a85"
INK, INK2, GRID = "#1f1f1e", "#5f5e58", "#e4e3de"
SCORES = [("late", "Training win rate, last 50k steps (primary)"),
          ("final", "Eval final.pt"),
          ("best", "Eval best.pt"),
          ("multi", "Eval multi-checkpoint")]
# pairs for P(X > Y): each added component, and the plain agent vs the full one; the dqn_per pairs
# add PER without Double and Double on top of PER (skipped while dqn_per has no finished seeds)
PAIRS = [("double", "dqn"), ("double_per", "double"), ("double_per_dueling", "double_per"),
         ("double_per_dueling", "dqn"), ("dqn_per", "dqn"), ("double_per", "dqn_per")]
# 2x2 Double x PER: (double, per) -> config
CELLS = {(0, 0): "dqn", (0, 1): "dqn_per", (1, 0): "double", (1, 1): "double_per"}
N_BOOT = 5000
# Baseline algorithms (train.py / run_baselines.py, BASELINES.md), put next to the ablation in combined.png when
# --baselines names their runs root. Their own colors (validated as a line set, adjacent pairs): within a panel
# every method has its own hue, and every mark also carries its name (tick label / legend).
BASELINES = ["dqn", "ppo", "ppo_tuned", "rainbow", "btr"]
BL_LABEL = {"dqn": "DQN (Mnih et al. 2015)", "ppo": "PPO", "ppo_tuned": "PPO (tuned)", "rainbow": "Rainbow",
            "btr": "BTR"}
BL_TICK = {"dqn": "DQN\n(Mnih et al.\n2015)", "ppo": "PPO", "ppo_tuned": "PPO\n(tuned)", "rainbow": "Rainbow",
           "btr": "BTR"}
BL_COLOR = {"dqn": "#008a17", "ppo": "#d6489a", "ppo_tuned": "#9a6324", "rainbow": "#5a4fcf", "btr": "#ec4647"}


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


def winrate(rows):
    rows = [r for r in rows if r.get("outcome") in ("win", "loss")] or rows
    return 100.0 * sum(int(fnum(r["win"]) == 1) for r in rows) / len(rows) if rows else float("nan")


def load(root, late_from):
    data = {}  # config -> seed -> dict
    for cfg in CONFIGS:
        for d in sorted(glob.glob(os.path.join(root, cfg, "seed*"))):
            seed = int(os.path.basename(d)[4:])
            v = {"dir": d, "done": os.path.exists(os.path.join(d, "DONE")),
                 "train": read(os.path.join(d, "episodes.csv")),
                 "final": read(os.path.join(d, "eval.csv")),
                 "best": read(os.path.join(d, "eval_best.csv")),
                 "snaps": {}}
            for p in glob.glob(os.path.join(d, "eval_s*.csv")):
                tag = os.path.basename(p)[len("eval_"):-len(".csv")]
                if os.path.exists(os.path.join(d, "EVAL_%s_DONE" % tag.upper())):
                    v["snaps"][tag] = read(p)
            late = [r for r in v["train"] if fnum(r["global_step"]) > late_from
                    and r.get("outcome") in ("win", "loss") and fnum(r.get("boss_start_frac", 1)) >= 0.999]
            v["score"] = {
                "late": winrate(late) if late else float("nan"),
                "final": winrate(v["final"]) if v["final"] else float("nan"),
                "best": winrate(v["best"]) if v["best"] else float("nan"),
                # equal weight per checkpoint: snapshots + final.pt
                "multi": (float(np.mean([winrate(r) for r in v["snaps"].values()] + [winrate(v["final"])]))
                          if v["snaps"] and v["final"] else float("nan")),
            }
            v["n_late"] = len(late)
            data.setdefault(cfg, {})[seed] = v
    return data


def seeds_of(data, cfg, key):
    """Per-seed scores of the finished seeds that have this score."""
    return [v["score"][key] for s, v in sorted(data.get(cfg, {}).items())
            if v["done"] and not np.isnan(v["score"][key])]


def active(data):
    """CONFIGS that have at least one finished seed, in CONFIGS order."""
    return [c for c in CONFIGS if any(v["done"] for v in data.get(c, {}).values())]


def iqm(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    if n == 0:
        return float("nan")
    cut = int(np.floor(0.25 * n))
    return float(x[cut:n - cut].mean())


def boot_iqm(x, rng):
    x = np.asarray(x, float)
    if len(x) == 0:
        return float("nan"), float("nan")
    b = [iqm(x[rng.integers(0, len(x), len(x))]) for _ in range(N_BOOT)]
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def poi(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(np.mean((x[:, None] > y[None, :]) + 0.5 * (x[:, None] == y[None, :])))


def boot_poi(x, y, rng):
    x, y = np.asarray(x, float), np.asarray(y, float)
    b = [poi(x[rng.integers(0, len(x), len(x))], y[rng.integers(0, len(y), len(y))]) for _ in range(N_BOOT)]
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def factorial(data, rng):
    """2x2 Double x PER on the primary score, or None until all four cells have finished seeds.

    Effects are differences of cell means in percentage points: a main effect is the mean of its
    two simple effects (one per level of the other factor), the interaction is (PER effect with
    Double) - (PER effect without Double). P(improvement) of a factor is the mean of the two
    within-level P(X > Y), so seeds are only compared at the same level of the other factor.
    95% CIs: stratified bootstrap (seeds resampled within each cell)."""
    x = {k: np.asarray(seeds_of(data, c, "late"), float) for k, c in CELLS.items()}
    if any(len(v) == 0 for v in x.values()):
        return None

    def effects(m):
        return {"double": ((m[1, 0] - m[0, 0]) + (m[1, 1] - m[0, 1])) / 2,
                "per": ((m[0, 1] - m[0, 0]) + (m[1, 1] - m[1, 0])) / 2,
                "inter": (m[1, 1] - m[1, 0]) - (m[0, 1] - m[0, 0])}

    def probs(v):
        return {"double": (poi(v[1, 0], v[0, 0]) + poi(v[1, 1], v[0, 1])) / 2,
                "per": (poi(v[0, 1], v[0, 0]) + poi(v[1, 1], v[1, 0])) / 2}

    est = effects({k: v.mean() for k, v in x.items()})
    pr = probs(x)
    be, bp = [], []
    for _ in range(N_BOOT):
        r = {k: v[rng.integers(0, len(v), len(v))] for k, v in x.items()}
        be.append(effects({k: v.mean() for k, v in r.items()}))
        bp.append(probs(r))

    def ci(bs, k):
        vals = [b[k] for b in bs]
        return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

    rows = []
    for k, name in (("double", "Double (main effect)"), ("per", "PER (main effect)"),
                    ("inter", "Double x PER interaction")):
        rows.append(dict(key=k, name=name, d=float(est[k]), d_ci=ci(be, k),
                         p=pr.get(k), p_ci=ci(bp, k) if k in pr else None))
    cells = {}
    for k, v in x.items():
        b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(N_BOOT)]
        cells[k] = (float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), len(v))
    return dict(rows=rows, cells=cells)


def fig_factorial(fac, out, plt):
    """Interaction plot: cell mean (+ 95% CI) of the primary score, PER off/on, one line per Double level."""
    path = os.path.join(out, "factorial.png")
    if fac is None:
        if os.path.exists(path):
            os.remove(path)
        return
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    style(ax)
    for dbl, ls in ((0, "-"), (1, "--")):
        xs = np.array([0.0, 1.0]) + (0.03 if dbl else -0.03)
        ms = [fac["cells"][(dbl, per)][0] for per in (0, 1)]
        ax.plot(xs, ms, color=INK2, lw=1.2, ls=ls, zorder=2, label="Double " + ("on" if dbl else "off"))
        for x, per in zip(xs, (0, 1)):
            m, lo, hi, n = fac["cells"][(dbl, per)]
            c = COLOR[CELLS[(dbl, per)]]
            ax.plot([x, x], [lo, hi], color=c, lw=2.5, alpha=0.55, solid_capstyle="round", zorder=3)
            ax.scatter([x], [m], s=60, color=c, edgecolor="white", lw=1.5, zorder=4)
            ax.text(x + 0.06, m, "%s %.0f%% (n=%d)" % (LABEL[CELLS[(dbl, per)]], m, n), fontsize=8,
                    color=INK, va="center")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["PER off", "PER on"], fontsize=9, color=INK)
    ax.set_xlim(-0.3, 1.75)
    ax.set_ylim(-3, 103)
    ax.set_ylabel("Late training win rate (%), mean over seeds", fontsize=9, color=INK2)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Double x PER: cell mean + 95% bootstrap CI (parallel lines = no interaction)",
                 fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def style(ax, grid_axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_summary(data, stats, rnd, out, plt):
    cfgs = active(data)
    keys = [(k, t) for k, t in SCORES if any(seeds_of(data, c, k) for c in cfgs)]
    fig, axes = plt.subplots(1, len(keys), figsize=((0.8 * len(cfgs) + 0.9) * len(keys), 4.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (key, title) in zip(axes, keys):
        style(ax)
        ticks = []
        for i, cfg in enumerate(cfgs):
            vals = seeds_of(data, cfg, key)
            m, lo, hi = stats[cfg][key]
            ticks.append(TICK[cfg] + ("\nIQM %.0f%% (n=%d)" % (m, len(vals)) if vals else "\n(no runs)"))
            if not vals:
                continue
            ax.plot([i, i], [lo, hi], color=COLOR[cfg], lw=2.5, alpha=0.55, solid_capstyle="round", zorder=2)
            ax.plot([i - 0.22, i + 0.22], [m, m], color=INK, lw=2, zorder=4)
            xs = i + (np.linspace(-0.12, 0.12, len(vals)) if len(vals) > 1 else np.zeros(1))
            ax.scatter(xs, vals, s=44, color=COLOR[cfg], edgecolor="white", lw=1.5, zorder=3)
        if rnd is not None and key != "late":
            ax.axhline(rnd, color=RANDOM_COLOR, lw=1.5, ls="--", zorder=1)
            ax.text(len(cfgs) - 0.5, rnd + 1.5, "random %.0f%%" % rnd, ha="right", va="bottom",
                    fontsize=8, color=INK2)
        ax.set_xticks(range(len(cfgs)))
        ax.set_xticklabels(ticks, fontsize=8, color=INK)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_ylim(-3, 103)
    axes[0].set_ylabel("Win rate (%) per seed", fontsize=9, color=INK2)
    fig.suptitle("Black bar = IQM over seeds, colored bar = 95% stratified bootstrap CI, dots = seeds",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "summary.png"), dpi=150)
    plt.close(fig)


def fig_improvement(rows, out, plt):
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(9, 0.65 * len(rows) + 1.4))
    style(ax, grid_axis="x")
    for i, r in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([r["lo"], r["hi"]], [y, y], color=COLOR[r["x"]], lw=3, alpha=0.6, solid_capstyle="round")
        ax.scatter([r["p"]], [y], s=60, color=COLOR[r["x"]], edgecolor="white", lw=1.5, zorder=3)
        ax.text(1.02, y, "%.2f [%.2f, %.2f]" % (r["p"], r["lo"], r["hi"]), va="center", fontsize=8, color=INK2,
                transform=ax.get_yaxis_transform())
    ax.axvline(0.5, color=INK2, lw=1, ls="--")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(["P(%s > %s)  n=%d vs %d" % (LABEL[r["x"]], LABEL[r["y"]], r["nx"], r["ny"])
                        for r in reversed(rows)], fontsize=9, color=INK)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Probability of improvement on the primary score (0.5 = no difference)", fontsize=9, color=INK2)
    ax.set_title("Does the added component help? (late training win rate, 95% bootstrap CI)",
                 fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "improvement.png"), dpi=150)
    plt.close(fig)


def fig_eval_boss_hp(data, random_rows, out, plt):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    groups = [("random", random_rows)] if random_rows else []
    for ax, tag, title in ((axes[0], "final", "Final checkpoint"), (axes[1], "best", "Best checkpoint")):
        style(ax)
        cols = groups + [(cfg, [r for v in data.get(cfg, {}).values() if v["done"] for r in v[tag]])
                         for cfg in active(data)]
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


def rolling_on_grid(rows, key, grid, window=50, step_key="global_step"):
    steps = np.array([fnum(r[step_key]) for r in rows])
    if key == "boss_left":
        vals = np.array([0.0 if int(fnum(r["win"])) == 1 else fnum(r["boss_hp_frac_end"]) * 100 for r in rows])
    else:
        vals = np.array([fnum(r["win"]) * 100 for r in rows])
    if len(vals) < window:
        return None
    roll = np.convolve(vals, np.ones(window) / window, mode="valid")
    return np.interp(grid, steps[window - 1:], roll, left=np.nan, right=np.nan)


def fig_train(data, late_from, max_steps, out, plt):
    grid = np.linspace(0, max_steps, 301)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key, ylabel in ((axes[0], "win", "Training win rate (%)"),
                            (axes[1], "boss_left", "Boss HP left at episode end (%)")):
        style(ax)
        ax.axvspan(late_from / 1000, max_steps / 1000, color=GRID, alpha=0.45, lw=0, zorder=0)
        for cfg in active(data):
            ys = []
            for v in data.get(cfg, {}).values():
                if not v["done"]:
                    continue
                y = rolling_on_grid(v["train"], key, grid)
                if y is not None:
                    ax.plot(grid / 1000, y, color=COLOR[cfg], lw=0.8, alpha=0.3)
                    ys.append(y)
            if ys:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    m = np.nanmean(np.vstack(ys), axis=0)
                ax.plot(grid / 1000, m, color=COLOR[cfg], lw=2, label="%s (n=%d)" % (LABEL[cfg], len(ys)))
        ax.set_xlabel("Env steps (k)", fontsize=9, color=INK2)
        ax.set_ylabel(ylabel, fontsize=9, color=INK2)
        ax.set_xlim(0, max_steps / 1000)
        ax.set_ylim(-2, 102)
    axes[0].text(late_from / 1000 + 1, 99, "primary\nscore window", fontsize=8, color=INK2, va="top")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Training (epsilon-greedy), rolling mean of 50 episodes; thick = mean over seeds, thin = seeds",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "train_curves.png"), dpi=150)
    plt.close(fig)


def load_baselines(root, late_from):
    """Baseline runs (train.py): <root>/<algo>/seed<k>/episodes.csv holds training and eval episodes.
    late  = training win rate after late_from (full fights that ended in a win or a loss), as for the ablation
    final = the greedy eval at the last eval point (20 episodes at the budget), the counterpart of final.pt"""
    data = {}
    for algo in BASELINES:
        for d in sorted(glob.glob(os.path.join(root, algo, "seed*"))):
            seed = int(os.path.basename(d)[4:])
            rows = read(os.path.join(d, "episodes.csv"))
            train = [r for r in rows if r["is_eval"] == "0" and r.get("outcome") in ("win", "loss")
                     and fnum(r.get("boss_start_frac", 1)) >= 0.999]
            ev = [r for r in rows if r["is_eval"] == "1"]
            last = max((int(fnum(r["eval_point"])) for r in ev), default=None)
            final = [r for r in ev if int(fnum(r["eval_point"])) == last] if ev else []
            late = [r for r in train if fnum(r["env_step"]) > late_from]
            data.setdefault(algo, {})[seed] = {
                "dir": d, "done": os.path.exists(os.path.join(d, "DONE")), "train": train, "final_rows": final,
                "n_late": len(late), "n_final": len(final),
                "score": {"late": winrate(late) if late else float("nan"),
                          "final": winrate(final) if final else float("nan")}}
    return data


def fig_combined(data, bl, bl_stats, stats, rnd, late_from, max_steps, out, plt):
    """One figure: baselines and ablation side by side on the primary score and the final greedy eval
    (top), and their training curves (bottom, one panel per group so each method keeps its own color)."""
    cols = [("bl", a, BL_TICK[a], BL_COLOR[a], bl_stats[a]) for a in BASELINES
            if any(v["done"] for v in bl.get(a, {}).values())]
    n_bl = len(cols)
    cols += [("ab", c, TICK[c], COLOR[c], stats[c]) for c in active(data)]
    xpos = [i if i < n_bl else i + 1 for i in range(len(cols))]  # one empty slot between the groups

    def vals_of(group, name, key):
        return seeds_of(bl if group == "bl" else data, name, key)

    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], hspace=0.42, wspace=0.08,
                          left=0.06, right=0.99, top=0.88, bottom=0.07)
    top = [fig.add_subplot(gs[0, 0])]
    top.append(fig.add_subplot(gs[0, 1], sharey=top[0]))
    panels = (("late", "a  Training win rate, last 50k steps (primary)"),
              ("final", "b  Greedy eval of the final policy (20 fights)"))
    for ax, (key, title) in zip(top, panels):
        style(ax)
        ticks = []
        for x, (group, name, tick, color, st) in zip(xpos, cols):
            vals = vals_of(group, name, key)
            m, lo, hi = st[key]
            ticks.append(tick + ("\n%.0f%%" % m if vals else "\n–"))
            if not vals:
                continue
            ax.plot([x, x], [lo, hi], color=color, lw=2.5, alpha=0.55, solid_capstyle="round", zorder=2)
            ax.plot([x - 0.24, x + 0.24], [m, m], color=INK, lw=2, zorder=4)
            xs = x + (np.linspace(-0.13, 0.13, len(vals)) if len(vals) > 1 else np.zeros(1))
            ax.scatter(xs, vals, s=40, color=color, edgecolor="white", lw=1.5, zorder=3)
        if n_bl:
            ax.axvline(n_bl, color=GRID, lw=1.2, zorder=1)
            nb = sorted({len(vals_of("bl", c[1], key)) for c in cols[:n_bl]})
            na = sorted({len(vals_of("ab", c[1], key)) for c in cols[n_bl:]})
            ax.text((n_bl - 1) / 2, 106, "Baselines (%s seeds)" % "/".join(map(str, nb)), ha="center",
                    fontsize=9, color=INK2)
            ax.text(n_bl + 1 + (len(cols) - n_bl - 1) / 2, 106, "Ablation (%s seeds)" % "/".join(map(str, na)),
                    ha="center", fontsize=9, color=INK2)
        if rnd is not None and key == "final":
            ax.axhline(rnd, color=RANDOM_COLOR, lw=1.5, ls="--", zorder=1)
            ax.text(xpos[-1] + 0.45, rnd + 1.5, "random %.0f%%" % rnd, ha="right", va="bottom", fontsize=8,
                    color=INK2)
        ax.set_xticks(xpos)
        ax.set_xticklabels(ticks, fontsize=8, color=INK)
        ax.set_xlim(-0.6, xpos[-1] + 0.6)
        ax.set_ylim(-3, 103)
        ax.set_title(title, fontsize=10, color=INK, loc="left", pad=26)
    plt.setp(top[1].get_yticklabels(), visible=False)
    top[0].set_ylabel("Win rate (%)", fontsize=9, color=INK2)

    grid = np.linspace(0, max_steps, 301)
    bottom = [fig.add_subplot(gs[1, 0])]
    bottom.append(fig.add_subplot(gs[1, 1], sharey=bottom[0]))
    groups = ((bottom[0], "c  Baselines: training win rate", bl, [c for g, c, *_ in cols if g == "bl"],
               BL_LABEL, BL_COLOR, "env_step"),
              (bottom[1], "d  Ablation: training win rate", data, [c for g, c, *_ in cols if g == "ab"],
               LABEL, COLOR, "global_step"))
    for ax, title, src, names, label, color, step_key in groups:
        style(ax)
        ax.axvspan(late_from / 1000, max_steps / 1000, color=GRID, alpha=0.45, lw=0, zorder=0)
        for name in names:
            ys = []
            for v in src.get(name, {}).values():
                if not v["done"]:
                    continue
                y = rolling_on_grid(v["train"], "win", grid, step_key=step_key)
                if y is not None:
                    ax.plot(grid / 1000, y, color=color[name], lw=0.7, alpha=0.25)
                    ys.append(y)
            if ys:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    m = np.nanmean(np.vstack(ys), axis=0)
                ax.plot(grid / 1000, m, color=color[name], lw=2, label="%s (n=%d)" % (label[name], len(ys)))
        ax.set_xlabel("Env steps (k)", fontsize=9, color=INK2)
        ax.set_xlim(0, max_steps / 1000)
        ax.set_ylim(-2, 102)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        ax.text(late_from / 1000 + 1.5, 3, "primary-score\nwindow", fontsize=8, color=INK2, va="bottom")
    plt.setp(bottom[1].get_yticklabels(), visible=False)
    bottom[0].set_ylabel("Win rate (%), rolling 50 episodes", fontsize=9, color=INK2)
    fig.suptitle("Baselines vs ablation, same environment and budget (%dk env steps)" % (max_steps // 1000),
                 fontsize=12, color=INK, x=0.01, ha="left")
    fig.text(0.01, 0.935, "Top: black bar = IQM over seeds, colored bar = 95% stratified bootstrap CI, dots = seeds."
             "  Bottom: thick = mean over seeds, thin = seeds (epsilon-greedy / noisy / stochastic training "
             "policy).", fontsize=9, color=INK2, ha="left")
    fig.savefig(os.path.join(out, "combined.png"), dpi=150)
    plt.close(fig)


def baseline_lines(bl, bl_stats, args):
    """README section: the baselines next to the ablation table."""
    L = ["", "## Baselines (%s)" % args.baselines.replace(os.sep, "/"), "",
         "Same environment, reward and %dk-step budget, trained by `train.py` with each algorithm's own "
         "hyperparameters (BASELINES.md). Primary score as above (training episodes after %dk steps). "
         "Final eval: the greedy eval at the budget (20 fights per seed), the counterpart of final.pt. "
         "Note: DQN (Mnih et al. 2015) keeps epsilon 0.1 in training, so its training win rate is lower than its greedy "
         "eval; Rainbow has the hyperparameters of the ablation's Double+PER+Dueling."
         % (args.max_steps // 1000, args.late_from // 1000), "",
         "| Algorithm | Seeds | Late training (primary) | Final eval | Per seed: late training | Per seed: final eval |",
         "|---|---|---|---|---|---|"]
    for a in BASELINES:
        if not any(v["done"] for v in bl.get(a, {}).values()):
            continue
        ps = lambda k: ", ".join("s%d %.0f" % (s, v["score"][k]) for s, v in sorted(bl[a].items())
                                 if v["done"] and not np.isnan(v["score"][k])) or "–"
        L.append("| %s | %d | %s | %s | %s | %s |" % (BL_LABEL[a], len(seeds_of(bl, a, "late")),
                                                     fmt_ci(*bl_stats[a]["late"]), fmt_ci(*bl_stats[a]["final"]),
                                                     ps("late"), ps("final")))
    unf = ["- %s seed %d: not finished, not included" % (BL_LABEL[a], s)
           for a in BASELINES for s, v in sorted(bl.get(a, {}).items()) if not v["done"]]
    if unf:
        L += [""] + unf
    L += ["", "![baselines vs ablation](combined.png)"]
    return L


def fmt_ci(m, lo, hi):
    return "–" if np.isnan(m) else "%.0f [%.0f, %.0f]" % (m, lo, hi)


def run_configs(data):
    """[(config name, seed, config.json)] of the finished runs."""
    out = []
    for cfg in CONFIGS:
        for s, v in sorted(data.get(cfg, {}).items()):
            p = os.path.join(v["dir"], "config.json")
            if v["done"] and os.path.exists(p):
                with open(p) as f:
                    out.append((cfg, s, json.load(f)))
    return out


def mod_step_frames():
    """STEP_FRAMES of lib/mod_env.py (read as text: importing it needs the mod's dependencies)."""
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib", "mod_env.py")) as f:
            m = re.search(r"^STEP_FRAMES\s*=\s*(\d+)", f.read(), re.M)
        return int(m.group(1)) if m else None
    except OSError:
        return None


def g(x):
    """Compact number: 0.0001 -> 1e-04, 30000 -> 30000, 0.25 -> 0.25."""
    return "%g" % x if isinstance(x, (int, float)) else str(x)


def setting_lines(data, args):
    """The setting paragraph, from the finished runs' own config.json (never hard-coded), plus every
    key whose value differs between runs."""
    runs = run_configs(data)
    if not runs:
        return ["Setting: no finished runs."]
    backend = lambda c: c.get("backend", "realtime")  # runs before the mod env have no backend key

    def one(k):
        vals = {json.dumps(c.get(k)) for _, _, c in runs}
        return runs[0][2].get(k) if len(vals) == 1 else None

    c0 = runs[0][2]
    v = lambda k: g(c0.get(k)) if one(k) is not None or all(c.get(k) is None for _, _, c in runs) else "(differs)"
    parts = []
    if one("backend") is None and len({backend(c) for _, _, c in runs}) > 1:
        env = "MIXED environments (see below)"
    elif backend(c0) == "mod":
        sf = mod_step_frames()
        env = ("lockstep modded Dead Cells (RLBridge mod, `--backend mod`): the game only advances when the agent "
               "acts, %s per agent step with the same key timing and observation as the real-time env, so game "
               "speed and compute time do not affect the fight" % ("%d game frames" % sf if sf else "a fixed number of game frames"))
    else:
        env = "real-time Dead Cells at %sx game speed" % g(one("game_speed")) if one("game_speed") is not None \
            else "real-time Dead Cells (game speed differs between runs, see below)"
    parts.append("Environment: %s." % env)
    if one("max_steps") is not None:
        parts.append("Budget: %dk env steps per run (an episode ends after at most %s steps)."
                     % (one("max_steps") // 1000, v("max_episode_steps")))
    else:
        parts.append("Budget: differs between runs (see below).")
    if c0.get("reward") == "race":
        parts.append("Reward: race reward (lambda %s, win bonus %s)." % (v("reward_lambda"), v("reward_win_bonus")))
    else:
        parts.append("Reward: %s." % c0.get("reward"))
    p_enr = c0.get("enrage_start_prob") or 0
    parts.append("No enrage curriculum (every episode is a full fight)." if p_enr == 0 else
                 "Enrage curriculum: %.0f%% of training episodes start at %.0f%% boss HP."
                 % (100 * p_enr, 100 * c0.get("enrage_start_frac", 0)))
    parts.append("Learner: batch %s, gamma %s, Adam lr %s, soft target update tau %s, replay capacity %s, "
                 "one update every %s env steps; epsilon %s -> %s (exponential, %s-step scale)."
                 % tuple(v(k) for k in ("batch_size", "gamma", "lr", "tau", "capacity", "train_every",
                                        "eps_start", "eps_end", "eps_decay")))
    per_runs = [c for _, _, c in runs if c.get("per")]
    if per_runs:
        c = per_runs[0]
        parts.append("PER (configs with PER): alpha %s, beta %s -> %s (%s-step scale), priority floor %s."
                     % tuple(g(c.get(k)) for k in ("alpha", "beta_start", "beta_end", "beta_decay", "min_prob")))
    if c0.get("snapshot_every"):
        parts.append("Checkpoints: policy snapshots every %dk steps from %dk; best.pt = best %s-episode mean "
                     "training return." % (c0["snapshot_every"] // 1000, c0.get("snapshot_from", 0) // 1000,
                                           g(c0.get("best_window"))))
    parts.append("Only finished seeds.")
    # keys that should be equal across runs (not the config's own double/per/dueling/seed)
    keys = ("backend", "game_speed", "max_steps", "max_episode_steps", "reward", "reward_lambda", "reward_win_bonus",
            "enrage_start_prob", "enrage_start_frac", "batch_size", "gamma", "lr", "tau", "eps_start", "eps_end",
            "eps_decay", "capacity", "train_every", "alpha", "beta_start", "beta_end", "beta_decay", "min_prob",
            "best_window", "snapshot_every", "snapshot_from")
    diffs = []
    for k in keys:
        if k == "game_speed" and all(backend(c) == "mod" for _, _, c in runs):
            continue  # not used by the lockstep env (config.json keeps the parser default)
        if k in ("alpha", "beta_start", "beta_end", "beta_decay", "min_prob"):
            rs = [r for r in runs if r[2].get("per")]
        else:
            rs = runs
        by = {}
        for cfg, s, c in rs:
            by.setdefault(json.dumps(backend(c) if k == "backend" else c.get(k)), []).append("%s s%d" % (LABEL[cfg], s))
        if len(by) > 1:
            diffs.append("`%s`: %s" % (k, "; ".join("%s (%s)" % (val, ", ".join(w)) for val, w in sorted(by.items()))))
    lines = ["Setting (from the runs' config.json): " + " ".join(parts)]
    if diffs:
        lines += ["", "**Settings that differ between runs:** " + " · ".join(diffs)]
    return lines


def late_window_text(data, args):
    """Epsilon at the start of the primary-score window and the episodes per seed in it."""
    runs = run_configs(data)
    eps = ""
    if runs:
        c = runs[0][2]
        e = c["eps_end"] + (c["eps_start"] - c["eps_end"]) * math.exp(-args.late_from / c["eps_decay"])
        eps = "epsilon %.2f there, " % e
    n = [v["n_late"] for cfg in CONFIGS for v in data.get(cfg, {}).values() if v["done"]]
    eps_n = "%d-%d full fights per seed" % (min(n), max(n)) if n else "no finished seeds"
    return eps + eps_n


def write_outputs(data, stats, pairs, fac, random_rows, args, out, bl_lines=None):
    with open(os.path.join(out, "scores.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["config", "seed", "done", "late_train_winrate", "late_train_episodes", "final_eval_winrate",
                    "best_eval_winrate", "multi_ckpt_eval_winrate", "snapshots_evaluated"])
        num = lambda x: "" if np.isnan(x) else "%.1f" % x
        for cfg in CONFIGS:
            for s, v in sorted(data.get(cfg, {}).items()):
                sc = v["score"]
                w.writerow([cfg, s, int(v["done"]), num(sc["late"]), v["n_late"], num(sc["final"]),
                            num(sc["best"]), num(sc["multi"]), " ".join(sorted(v["snaps"]))])

    def per_seed(cfg, k):
        return ", ".join("s%d %.0f" % (s, v["score"][k]) for s, v in sorted(data.get(cfg, {}).items())
                         if v["done"] and not np.isnan(v["score"][k])) or "–"

    L = ["# Ablation results (%s)" % args.root.replace(os.sep, "/"), ""] + setting_lines(data, args) + ["",
         "**Primary score: training win rate over the last 50k steps** (episodes after %dk steps; %s). "
         "It averages the late policy instead of one checkpoint, and every run "
         "has it. Eval scores: 20 greedy fights per checkpoint (final.pt, best.pt); multi-checkpoint = mean over "
         "the evaluated policy snapshots (10 fights each; the 150k one of a run continued from 150k reuses its "
         "20-fight final.pt eval) and final.pt, only for runs with snapshots."
         % (args.late_from // 1000, late_window_text(data, args)), "",
         "Over seeds: IQM (interquartile mean; equals the mean for n <= 3) with a 95% stratified bootstrap CI "
         "(Agarwal et al. 2021). With 2-4 seeds the CIs are optimistic; read them as descriptive.", "",
         "| Config | Seeds | Late training (primary) | final.pt eval | best.pt eval | Multi-ckpt eval |",
         "|---|---|---|---|---|---|"]
    if random_rows:
        L.append("| Random | 1 | – | %.0f | – | – |" % winrate(random_rows))
    for cfg in active(data):
        n = len(seeds_of(data, cfg, "late"))
        L.append("| %s | %d | %s |" % (LABEL[cfg], n, " | ".join(fmt_ci(*stats[cfg][k]) for k, _ in SCORES)))
    L += ["", "Per seed (win rate %):", "", "| Config | Late training | final.pt | best.pt | Multi-ckpt |",
          "|---|---|---|---|---|"]
    for cfg in active(data):
        L.append("| %s | %s |" % (LABEL[cfg], " | ".join(per_seed(cfg, k) for k, _ in SCORES)))
    L += bl_lines or []
    L += ["", "## Probability of improvement (primary score)", "",
          "P(X > Y): chance that a random seed of X has a higher score than a random seed of Y (ties 1/2), "
          "95% bootstrap CI. 0.5 = no difference; a CI that contains 0.5 means the seeds cannot tell them apart.", "",
          "| X | Y | Seeds | P(X > Y) | 95% CI |", "|---|---|---|---|---|"]
    for r in pairs:
        L.append("| %s | %s | %d vs %d | %.2f | [%.2f, %.2f] |" % (LABEL[r["x"]], LABEL[r["y"]], r["nx"], r["ny"],
                                                                 r["p"], r["lo"], r["hi"]))
    if fac is not None:
        c = fac["cells"]
        L += ["", "## Double x PER (2x2, primary score)", "",
              "DQN, DQN+PER, Double and Double+PER form a 2x2 design. A main effect is the mean of its two simple "
              "effects (one per level of the other factor), in percentage points of the late training win rate; "
              "P(improvement) is the mean of the two within-level P(X > Y). Each main effect therefore uses every "
              "seed of the four cells. 95% CIs: stratified bootstrap.", "",
              "| | PER off | PER on |", "|---|---|---|",
              "| Double off | DQN %.0f (n=%d) | DQN+PER %.0f (n=%d) |"
              % (c[0, 0][0], c[0, 0][3], c[0, 1][0], c[0, 1][3]),
              "| Double on | Double %.0f (n=%d) | Double+PER %.0f (n=%d) |"
              % (c[1, 0][0], c[1, 0][3], c[1, 1][0], c[1, 1][3]),
              "", "Cell values: mean over seeds (win rate %).", "",
              "| Effect | Δ win rate (pp) | 95% CI | P(improvement) | 95% CI |", "|---|---|---|---|---|"]
        for r in fac["rows"]:
            pp = ("%.2f" % r["p"], "[%.2f, %.2f]" % r["p_ci"]) if r["p"] is not None else ("–", "–")
            L.append("| %s | %+.1f | [%+.1f, %+.1f] | %s | %s |" % ((r["name"], r["d"]) + r["d_ci"] + pp))
    status = []
    for cfg in CONFIGS:
        for s, v in sorted(data.get(cfg, {}).items()):
            if not v["done"]:
                last = v["train"][-1]["global_step"] if v["train"] else 0
                status.append("- %s seed %d: training not finished (%.1fk steps), not included"
                              % (LABEL[cfg], s, fnum(last) / 1000))
    if status:
        L += ["", "Unfinished runs:", ""] + status
    L += ["", "## Figures", "", "![summary](summary.png)", "", "![probability of improvement](improvement.png)", "",
          "![eval boss hp](eval_boss_hp.png)", "", "![training curves](train_curves.png)", ""]
    if fac is not None:
        L += ["![double x per](factorial.png)", ""]
    L += ["Per-seed scores: [scores.csv](scores.csv)%s. Regenerate: `python plot_paper.py --root %s --random %s%s --out %s`"
          % (", [baseline_scores.csv](baseline_scores.csv)" if args.baselines else "",
             args.root.replace(os.sep, "/"), args.random.replace(os.sep, "/"),
             " --baselines %s" % args.baselines.replace(os.sep, "/") if args.baselines else "",
             out.replace(os.sep, "/")), ""]
    text = "\n".join(L)
    with open(os.path.join(out, "README.md"), "w", encoding="utf-8") as f:
        f.write(text)
    return text


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="runs_paper_180k")
    p.add_argument("--random", default=os.path.join("runs_tune", "random_3x", "seed0", "eval.csv"))
    p.add_argument("--out", default="results")
    p.add_argument("--max-steps", type=int, default=180000, help="training budget of the runs")
    p.add_argument("--late-from", type=int, default=None,
                   help="primary score: training episodes after this step (default: --max-steps - 50000)")
    p.add_argument("--baselines", default=None,
                   help="runs root of the baseline algorithms (run_baselines.py), e.g. runs_baselines_mod: adds "
                        "combined.png (baselines next to the ablation), a README section and baseline_scores.csv")
    a = p.parse_args(argv)
    if a.late_from is None:
        a.late_from = a.max_steps - 50000

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"

    os.makedirs(a.out, exist_ok=True)
    for old in ("eval_winrate.png",):  # replaced by summary.png
        if os.path.exists(os.path.join(a.out, old)):
            os.remove(os.path.join(a.out, old))
    data = load(a.root, a.late_from)
    random_rows = read(a.random)
    rnd = winrate(random_rows) if random_rows else None
    rng = np.random.default_rng(0)
    stats = {}
    for cfg in CONFIGS:
        stats[cfg] = {}
        for key, _ in SCORES:
            x = seeds_of(data, cfg, key)
            stats[cfg][key] = (iqm(x),) + boot_iqm(x, rng)
    pairs = []
    for x, y in PAIRS:
        sx, sy = seeds_of(data, x, "late"), seeds_of(data, y, "late")
        if sx and sy:
            lo, hi = boot_poi(sx, sy, rng)
            pairs.append(dict(x=x, y=y, nx=len(sx), ny=len(sy), p=poi(sx, sy), lo=lo, hi=hi))
    fac = factorial(data, rng)
    fig_summary(data, stats, rnd, a.out, plt)
    fig_factorial(fac, a.out, plt)
    fig_improvement(pairs, a.out, plt)
    fig_eval_boss_hp(data, random_rows, a.out, plt)
    fig_train(data, a.late_from, a.max_steps, a.out, plt)
    bl_lines = None
    if a.baselines:
        bl = load_baselines(a.baselines, a.late_from)
        bl_stats = {b: {k: (iqm(seeds_of(bl, b, k)),) + boot_iqm(seeds_of(bl, b, k), rng) for k in ("late", "final")}
                    for b in BASELINES}
        fig_combined(data, bl, bl_stats, stats, rnd, a.late_from, a.max_steps, a.out, plt)
        bl_lines = baseline_lines(bl, bl_stats, a)
        with open(os.path.join(a.out, "baseline_scores.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["algo", "seed", "done", "late_train_winrate", "late_train_episodes", "final_eval_winrate",
                        "final_eval_episodes"])
            for b in BASELINES:
                for s, v in sorted(bl.get(b, {}).items()):
                    w.writerow([b, s, int(v["done"])] + ["" if np.isnan(x) else "%.1f" % x for x in [v["score"]["late"]]]
                               + [v["n_late"]] + ["" if np.isnan(v["score"]["final"]) else "%.1f" % v["score"]["final"],
                                                  v["n_final"]])
    print(write_outputs(data, stats, pairs, fac, random_rows, a, a.out, bl_lines))


if __name__ == "__main__":
    main()
