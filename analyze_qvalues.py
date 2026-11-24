"""Why does one variant play worse than another? Q-value bias and where the boss damage comes from.

    python analyze_qvalues.py --runs-root runs_paper               # default eval (eval_steps.csv)
    python analyze_qvalues.py --runs-root runs_paper --tag best    # eval of best.pt (eval_best_steps.csv)

Needs the step logs that evaluate.py writes (eval[_TAG]_steps.csv, eval[_TAG]_boss_hits.csv);
evals from before the step log have none and are skipped.

1. Q-value bias (over-/underestimation). For every greedy step, the action net's Q(s, a) is
   compared with the discounted return that actually followed, G_t = sum_k gamma^k r_{t+k}
   (gamma and reward from the run's own config; eval plays full fights to the end, so G_t is
   exact - truncated / glitched / capture_lost episodes are left out). bias = mean(Q - G):
   > 0 the net expects more than it gets (overestimation, what Double DQN is meant to fix).
   Same for the move net (qm). Split by fight phase (boss HP) and by outcome.
2. Boss hits: hits and damage per episode, damage per attack press, the action at the hit step
   and the 1-2 steps before (the game registers a hit some steps after the key press), and the
   damage race per phase (boss HP taken vs own HP lost).

Outputs (--out, default analysis/): qvalue_report.md, qvalue_table.csv,
fig_q_calibration.png, fig_q_bias_phase.png
"""
# Anaconda numpy (MKL) and PyTorch each ship libiomp5md.dll; without this the process aborts with "OMP: Error #15"
import os as _os
_os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import collections
import csv
import json
import os
import warnings

import numpy as np

from analyze import discover, pretty, read_csv

ACTIONS = ["attack", "shield", "roll", "jump", "none"]
VALID = ("win", "loss")
# boss HP phases; the boss enrages at ~30% HP
PHASES = [("boss > 60%", 0.6, 1.01), ("boss 30-60%", 0.3, 0.6), ("boss < 30% (enraged)", -0.01, 0.3)]
# reference categorical palette, fixed order (slot follows the variant's position in ORDER)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def names_for(tag):
    t = ("_" + tag) if tag else ""
    return "eval%s.csv" % t, "eval%s_steps.csv" % t, "eval%s_boss_hits.csv" % t


def _num(v):
    return v if isinstance(v, float) else float("nan")


def load_run(d, tag):
    ev_name, st_name, bh_name = names_for(tag)
    st_path = os.path.join(d, st_name)
    if not os.path.exists(st_path):
        return None
    gamma = 0.99
    cfg_path = os.path.join(d, "config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            gamma = json.load(f).get("gamma", gamma)
    outcome = {int(r["episode"]): r["outcome"] for r in read_csv(os.path.join(d, ev_name))}
    by_ep = collections.defaultdict(list)
    for r in read_csv(st_path):
        by_ep[int(r["episode"])].append(r)
    episodes = []
    for e, rows in sorted(by_ep.items()):
        if outcome.get(e) not in VALID:
            continue
        rows.sort(key=lambda r: r["step_in_episode"])
        g, G = 0.0, np.empty(len(rows))
        for i in range(len(rows) - 1, -1, -1):
            g = rows[i]["reward"] + gamma * g
            G[i] = g
        episodes.append(dict(episode=e, outcome=outcome[e], rows=rows, G=G))
    boss = [r for r in read_csv(os.path.join(d, bh_name)) if outcome.get(int(r["episode"])) in VALID]
    return dict(dir=d, gamma=gamma, episodes=episodes, boss=boss)


def phase_of(frac):
    for i, (_, lo, hi) in enumerate(PHASES):
        if lo <= frac < hi:
            return i
    return len(PHASES) - 1


def run_metrics(run):
    """Per-run numbers (one seed)."""
    q, qm, G, ph, oc, gap = [], [], [], [], [], []
    taken = collections.defaultdict(lambda: np.zeros(len(PHASES)))  # boss / player damage per phase
    n_steps, n_attack = 0, 0
    for ep in run["episodes"]:
        for r, g in zip(ep["rows"], ep["G"]):
            n_steps += 1
            n_attack += r["action"] == "attack"
            p = phase_of(r["boss_frac_in"])
            taken["boss"][p] += _num(r["boss_damage"]) if r["boss_damage"] != "" else 0.0
            taken["player"][p] += _num(r["damage_taken"]) if r["damage_taken"] != "" else 0.0
            taken["steps"][p] += 1
            if r.get("explore") == 1.0 or r.get("q_taken", "") == "":
                continue
            q.append(r["q_taken"])
            qm.append(_num(r["qm_taken"]))
            G.append(g)
            ph.append(p)
            oc.append(ep["outcome"])
            gap.append(r["q_gap"])
    q, qm, G, ph, gap = map(np.asarray, (q, qm, G, ph, gap))
    oc = np.asarray(oc)
    m = dict(n_episodes=len(run["episodes"]), n_steps=n_steps, n_q=len(q))
    if len(q):
        m.update(q_mean=q.mean(), G_mean=G.mean(), bias=(q - G).mean(), bias_move=np.nanmean(qm - G),
                 abs_err=np.abs(q - G).mean(), corr=float(np.corrcoef(q, G)[0, 1]) if len(q) > 2 else np.nan,
                 q_gap=gap.mean())
        for i in range(len(PHASES)):
            s = ph == i
            m["bias_p%d" % i] = (q[s] - G[s]).mean() if s.any() else np.nan
        for o in VALID:
            s = oc == o
            m["bias_" + o] = (q[s] - G[s]).mean() if s.any() else np.nan
        m["_q"], m["_G"] = q, G
    # boss hits
    hits = run["boss"]
    n_ep = max(len(run["episodes"]), 1)
    m["boss_hits_per_ep"] = len(hits) / n_ep
    m["boss_dmg_per_ep"] = sum(h["boss_damage"] for h in hits) / n_ep
    m["boss_dmg_per_attack"] = sum(h["boss_damage"] for h in hits) / max(n_attack, 1)
    m["attack_share"] = n_attack / max(n_steps, 1)
    for lag in range(3):  # action at the hit step (lag 0) and 1 / 2 steps before
        cnt = collections.Counter()
        for h in hits:
            if lag == 0:
                a = h["action"]
            else:
                prev = h["prev_actions"].split("|") if isinstance(h["prev_actions"], str) and h["prev_actions"] else []
                a = prev[-lag] if len(prev) >= lag else None
            if a:
                cnt[a] += 1
        tot = max(sum(cnt.values()), 1)
        m["hit_attack_lag%d" % lag] = cnt["attack"] / tot
    for i in range(len(PHASES)):
        st = max(taken["steps"][i], 1)
        m["boss_dmg_per_step_p%d" % i] = taken["boss"][i] / st
        m["player_dmg_per_step_p%d" % i] = taken["player"][i] / st
        m["steps_share_p%d" % i] = taken["steps"][i] / max(n_steps, 1)
    return m


def fmt(vals, digits=2, scale=1.0):
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], float) * scale
    if not len(v):
        return "-"
    if len(v) == 1:
        return "%.*f" % (digits, v[0])
    return "%.*f ± %.*f" % (digits, v.mean(), digits, v.std(ddof=1))


def calibration(q, G, n_bins=10):
    """Mean Q per decile of the realized return G."""
    edges = np.quantile(G, np.linspace(0, 1, n_bins + 1))
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (G >= lo) & (G <= hi)
        if s.sum() >= 5:
            xs.append(G[s].mean())
            ys.append(q[s].mean())
    return np.asarray(xs), np.asarray(ys)


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot(results, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    withq = [(n, c, ms) for n, c, ms in results if any("_q" in m for m in ms)]
    if not withq:
        return []
    files = []
    # 1. calibration: mean predicted Q vs realized return (all seeds pooled)
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    lo, hi = np.inf, -np.inf
    for n, c, ms in withq:
        q = np.concatenate([m["_q"] for m in ms if "_q" in m])
        G = np.concatenate([m["_G"] for m in ms if "_q" in m])
        x, y = calibration(q, G)
        ax.plot(x, y, color=c, linewidth=2, marker="o", markersize=5, label=pretty(n))
        lo, hi = min(lo, x.min(), y.min()), max(hi, x.max(), y.max())
    ax.plot([lo, hi], [lo, hi], color=INK2, linewidth=1, linestyle="--", label="Q = return")
    ax.set_xlabel("Realized discounted return G (decile mean)", color=INK)
    ax.set_ylabel("Predicted Q(s, a)", color=INK)
    ax.set_title("Above the dashed line = overestimation", fontsize=9, color=INK2)
    _style(ax)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    files.append("fig_q_calibration.png")
    fig.savefig(os.path.join(out, files[-1]), dpi=200)
    plt.close(fig)
    # 2. bias per fight phase
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    k = len(withq)
    w = 0.8 / k
    for j, (n, c, ms) in enumerate(withq):
        vals = np.array([[m.get("bias_p%d" % i, np.nan) for i in range(len(PHASES))] for m in ms if "_q" in m])
        with warnings.catch_warnings():  # a phase no seed reached -> NaN bar, not a warning
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = np.nanmean(vals, 0)
            sd = np.nanstd(vals, 0, ddof=1) if len(vals) > 1 else None
        x = np.arange(len(PHASES)) + (j - (k - 1) / 2) * w
        ax.bar(x, mean, width=w * 0.9, color=c, yerr=sd, capsize=2, error_kw=dict(ecolor=INK2, lw=1),
               label=pretty(n))
    ax.axhline(0, color=INK2, linewidth=1)
    ax.set_xticks(range(len(PHASES)))
    ax.set_xticklabels([p[0] for p in PHASES], color=INK)
    ax.set_ylabel("Q − realized return (mean)", color=INK)
    _style(ax)
    ax.legend(fontsize=8, frameon=False, ncol=2)
    fig.tight_layout()
    files.append("fig_q_bias_phase.png")
    fig.savefig(os.path.join(out, files[-1]), dpi=200)
    plt.close(fig)
    return files


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-root", default="runs")
    p.add_argument("--out", default="analysis")
    p.add_argument("--tag", default="", help='eval tag: "" = eval_steps.csv, "best" = eval_best_steps.csv')
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    results, skipped = [], []
    for i, (name, dirs) in enumerate(discover(args.runs_root)):
        ms = []
        for d in dirs:
            run = load_run(d, args.tag)
            if run is None or not run["episodes"]:
                skipped.append(d)
                continue
            m = run_metrics(run)
            m["dir"], m["gamma"] = d, run["gamma"]
            ms.append(m)
        if ms:
            from analyze import ORDER
            slot = ORDER.index(name) if name in ORDER else i
            results.append((name, SERIES[slot % len(SERIES)], ms))

    src = "eval%s_steps.csv" % (("_" + args.tag) if args.tag else "")
    L = ["# Q-value bias and boss damage (%s)" % src, ""]
    if not results:
        L.append("No step logs found under %s. Run evaluate.py (it writes them since 2026-11-23)." % args.runs_root)
    else:
        L += ["Mean ± SD over seeds (n = seeds). Win/loss episodes only; Q columns use greedy steps only.", "",
              "## 1. Q-value bias", "",
              "G = discounted return that actually followed the step (gamma from the run's config). "
              "bias > 0: the net expects more return than it gets (overestimation).", "",
              "| Variant | n | episodes | mean Q | mean G | bias Q−G | bias (move net) | |Q−G| | corr(Q,G) | Q gap 1st−2nd |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        table = []
        for n, _, ms in results:
            g = lambda k, **kw: fmt([m.get(k) for m in ms], **kw)
            L.append("| %s | %d | %d | %s | %s | %s | %s | %s | %s | %s |" % (
                pretty(n), len(ms), sum(m["n_episodes"] for m in ms), g("q_mean"), g("G_mean"), g("bias"),
                g("bias_move"), g("abs_err"), g("corr"), g("q_gap", digits=3)))
            for m in ms:
                table.append(dict(variant=n, run_dir=m["dir"],
                                  **{k: (round(float(v), 6) if isinstance(v, (float, np.floating)) else v)
                                     for k, v in m.items() if not k.startswith("_") and k != "dir"}))
        L += ["", "Bias by fight phase and outcome:", "",
              "| Variant | " + " | ".join(p[0] for p in PHASES) + " | in wins | in losses |",
              "|---|" + "---|" * (len(PHASES) + 2)]
        for n, _, ms in results:
            g = lambda k: fmt([m.get(k) for m in ms])
            L.append("| %s | %s | %s | %s |" % (pretty(n), " | ".join(g("bias_p%d" % i) for i in range(len(PHASES))),
                                                g("bias_win"), g("bias_loss")))
        L += ["", "## 2. Boss hits", "",
              "| Variant | boss hits / ep | boss dmg / ep | boss dmg / attack press | attack share of steps "
              "| hit step was attack | attack 1 step before | attack 2 steps before |",
              "|---|---|---|---|---|---|---|---|"]
        for n, _, ms in results:
            g = lambda k, **kw: fmt([m.get(k) for m in ms], **kw)
            L.append("| %s | %s | %s | %s | %s%% | %s%% | %s%% | %s%% |" % (
                pretty(n), g("boss_hits_per_ep", digits=1), g("boss_dmg_per_ep", digits=0),
                g("boss_dmg_per_attack", digits=1), g("attack_share", digits=0, scale=100),
                g("hit_attack_lag0", digits=0, scale=100), g("hit_attack_lag1", digits=0, scale=100),
                g("hit_attack_lag2", digits=0, scale=100)))
        L += ["", "The column with the highest attack share is the game's hit delay in steps.", "",
              "## 3. Damage race per phase", "",
              "Per step: boss HP taken / own HP lost (absolute HP), and the share of steps spent in the phase.", "",
              "| Variant | " + " | ".join(p[0] for p in PHASES) + " |", "|---|" + "---|" * len(PHASES)]
        for n, _, ms in results:
            cells = []
            for i in range(len(PHASES)):
                cells.append("%s / %s (%s%% of steps)" % (
                    fmt([m["boss_dmg_per_step_p%d" % i] for m in ms], digits=0),
                    fmt([m["player_dmg_per_step_p%d" % i] for m in ms], digits=0),
                    fmt([m["steps_share_p%d" % i] for m in ms], digits=0, scale=100)))
            L.append("| %s | %s |" % (pretty(n), " | ".join(cells)))
        with open(os.path.join(args.out, "qvalue_table.csv"), "w", newline="") as f:
            keys = list(dict.fromkeys(k for r in table for k in r))
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(table)
        figs = plot(results, args.out)
        if figs:
            L += ["", "Figures: " + ", ".join(figs)]
    if skipped:
        L += ["", "Skipped (no %s or no win/loss episode): %s" % (src, ", ".join(skipped))]
    with open(os.path.join(args.out, "qvalue_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    # the report has ± and − in it; a Chinese-locale console (GBK) can't print them
    print("wrote %s (%d variants)" % (os.path.join(args.out, "qvalue_report.md"), len(results)))


if __name__ == "__main__":
    main()
