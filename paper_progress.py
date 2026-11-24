"""Progress of everything RUN_paper.bat trains (2026-11-03): one row per run, plus the time left.

    python paper_progress.py              (once)
    python paper_progress.py --watch 60   (refresh every 60 s; PROGRESS.bat does this)

The runs come from the same places RUN_paper.bat uses: the random baseline and
ABL_CONFIGS x ABL_SEEDS of RUN_paper.bat (runs_paper\\; since 2026-11-18 this includes
double_per_dueling). The baselines (runs_baselines\\) are not shown. Only reads files, so it
is safe to run while training (per-run detail: check_progress.py <run dir>).
"""
import argparse
import csv
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL_MIN = 15.0           # one 20-episode eval at 3x (measured 13-16 min)
STEPS_PER_MIN = 600.0     # used until a run of the paper setting has finished (measured 593-615)
ACTIVE_S = 180            # a file written this recently = that run is running now
RECENT = 20               # full-fight training episodes shown as "recent"


def bat_vars():
    with open(os.path.join(HERE, "RUN_paper.bat")) as f:
        return dict(re.findall(r"^set (\w+)=(.*)$", f.read(), re.M))


def runs():
    """[(label, run dir, train steps or None for an eval-only run, evals, tag)] in RUN_paper.bat's order."""
    v = bat_vars()
    steps = int(v["MAX_STEPS"])
    n_snap, snap_ep = int(v.get("SNAP_EVALS", 0)), int(v.get("SNAP_EPISODES", 10))
    snap_tags = [("s%dk" % (k // 1000), snap_ep) for k in range(steps - n_snap * 10000, steps, 10000)]
    out = [("random baseline", os.path.join(HERE, v["RANDOM_DIR"]), None, [("", 20)])]
    for s in v["ABL_SEEDS"].split():
        for c in v["ABL_CONFIGS"].split():
            d = os.path.join(HERE, v.get("ABL_ROOT", "runs_paper"), c, "seed%s" % s)
            # snapshot evals only for runs that have / will have snapshots (trained since 2026-11-24)
            snaps = os.path.isdir(os.path.join(d, "snapshots")) or not os.path.exists(os.path.join(d, "DONE"))
            out.append(("%s seed%s" % (c, s), d, steps, [("", 20), ("best", 20)] + (snap_tags if snaps else [])))
    return out


def rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def eval_result(d, tag):
    """(wins, finished episodes, done?) of one eval."""
    t = ("_" + tag) if tag else ""
    rs = [r for r in rows(os.path.join(d, "eval%s.csv" % t)) if r.get("outcome") in ("win", "loss")]
    return sum(r["outcome"] == "win" for r in rs), len(rs), os.path.exists(os.path.join(d, "EVAL%s_DONE" % t.upper()))


def last_write(d):
    names = ["episodes.csv"] + [n for n in (os.listdir(d) if os.path.isdir(d) else [])
                                if n.startswith("eval") and n.endswith(".csv")]
    ts = [os.path.getmtime(os.path.join(d, n)) for n in names if os.path.exists(os.path.join(d, n))]
    return max(ts) if ts else None


def run_info(label, d, steps, evals, rate):
    """One row of the table and the minutes this run still needs."""
    ep = rows(os.path.join(d, "episodes.csv"))
    done_train = steps is None or os.path.exists(os.path.join(d, "DONE"))
    at = int(ep[-1]["global_step"]) if ep else 0
    ev = [eval_result(d, t) for t, _ in evals]
    left = 0.0 if done_train else (steps - at) / rate
    left += sum(0.0 if ok else EVAL_MIN * max(0, n_ep - n) / 20.0 for (_, n, ok), (_, n_ep) in zip(ev, evals))
    lw = last_write(d)
    stopped = None  # training wrote summary.json after its last episode = it has exited (q / game error)
    sp = os.path.join(d, "summary.json")
    if not done_train and lw is not None and os.path.exists(sp) and os.path.getmtime(sp) >= lw - 1:
        with open(sp) as f:
            stopped = json.load(f).get("stop_reason")
    running = lw is not None and time.time() - lw < ACTIVE_S and stopped is None
    if all(ok for _, _, ok in ev) and done_train:
        state = "done"
    elif running:
        state = "TRAINING" if not done_train else "EVAL"
    elif done_train:
        state = "eval todo"
    elif ep or any(n for _, n, _ in ev):
        state = "stopped"
    else:
        state = "todo"
    full = [r for r in ep if float(r.get("boss_start_frac") or 1) > 0.9][-RECENT:]
    recent = ""
    if full and not done_train:
        recent = "last %d full: %d wins, boss left %.2f" % (
            len(full), sum(r["win"] == "1" for r in full), sum(float(r["boss_hp_frac_end"]) for r in full) / len(full))
    if stopped:
        recent = "stopped: %s; " % stopped + recent
    prog = "-" if steps is None else ("%6.1fk / %dk" % (at / 1000.0, steps // 1000))
    evs = "  ".join(("%s%d/%d" % ((t or "final") + " ", w, n)) + ("" if ok else "…") for (w, n, ok), (t, _) in zip(ev, evals) if n)
    return [label, state, prog, evs, recent], left, running


def measured_rate():
    """Training steps per minute (resets included) of the finished paper-setting runs."""
    st = h = 0.0
    for _, d, steps, _ in runs():
        try:
            with open(os.path.join(d, "summary.json")) as f:
                s = json.load(f)
        except (OSError, ValueError):
            continue
        if steps and os.path.exists(os.path.join(d, "DONE")) and s.get("wall_time_h"):
            st, h = st + s["global_step"], h + s["wall_time_h"]
    return (st / (h * 60), True) if h else (STEPS_PER_MIN, False)


def show():
    rate, measured = measured_rate()
    table, total, any_running, n_done = [], 0.0, False, 0
    for label, d, steps, evals in runs():
        row, left, running = run_info(label, d, steps, evals, rate)
        table.append(row)
        total += left
        any_running |= running
        n_done += row[1] == "done"
    w = [max(len(r[i]) for r in table) for i in range(4)]
    print(time.strftime("%Y-%m-%d %H:%M:%S"), " RUN_paper.bat progress: %d / %d runs done" % (n_done, len(table)))
    print()
    for r in table:
        print("  %-*s  %-*s  %-*s  %-*s  %s" % (w[0], r[0], w[1], r[1], w[2], r[2], w[3], r[3], r[4]))
    print()
    print("time left: about %.1f h of running (%.0f steps/min %s, %g min per eval)"
          % (total / 60, rate, "measured" if measured else "assumed", EVAL_MIN))
    if total > 0:
        print("finishes around %s if it runs without stopping" % time.strftime("%m-%d %H:%M", time.localtime(time.time() + total * 60)))
    if not any_running and total > 0:
        print("NOTHING IS RUNNING: double-click RUN_paper.bat (Dead Cells in front, input method English)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--watch", type=float, default=0, help="refresh every N seconds (0 = print once)")
    a = p.parse_args()
    while True:
        if a.watch:
            os.system("cls" if os.name == "nt" else "clear")
        show()
        sys.stdout.flush()
        if not a.watch:
            return
        time.sleep(a.watch)


if __name__ == "__main__":
    main()
