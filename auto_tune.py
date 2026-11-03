"""Automatic tuning loop (2026-11-01; the author asked for it to run unattended overnight).

Goal: find settings under which double_per_dueling (3x) wins at least `pass_wins` of the
`eval_episodes` greedy eval episodes (final.pt OR best.pt), then train the other seeds with exactly
the same settings.

    python auto_tune.py            (RUN_paper.bat does this in the DQN env)
    python auto_tune.py --status   (print what has been done, start nothing)

Everything is driven by tune_plan.json (until 11-01 11:00: auto_tune_plan.json, now only read by
the old process that was already running), which is RE-READ before every new training run, so
the plan can be changed while this runs (Claude's check-ins do that):
  candidates        settings to try in order, each {"name": folder suffix, "args": [train_ablation.py
                    options], "note": why}; "skip": true skips one. A candidate is trained on seed
                    `tune_seed` into runs_tune/<config>_<speed>x<name>/seed<k>, then eval'd (final.pt
                    and best.pt, 20 episodes each).
  pass_wins         wins needed in one of the two evals.
  seeds_after_pass  seeds trained (same settings) after the FIRST candidate that passes.
  stop              true = start no new training run (finishes nothing half-way; just exits).
Extending: if a candidate's "steps" is larger than what its run was trained for and its eval did not
pass, the run is continued from its resume.pt (same folder, same settings) instead of starting over:
its DONE, summary.json, final.pt (+ a copy of best.pt) and evals are first moved to
<run>/at_<k>k/ so the earlier result is kept, then it trains on to "steps" and is evaluated again.
State lives in the run folders (DONE / EVAL_DONE / EVAL_BEST_DONE / eval*.csv), so this can be
stopped (q) and restarted at any time. Log: runs_tune/auto_log.txt; summary: runs_tune/AUTO_STATUS.json.
Exit: 0 all done, 2 q, 3 game / RunGuard error, 4 no candidate left, 5 plan says stop, 1 other.
"""
import argparse
import csv
import glob
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
FLAGS = {"dqn": (0, 0, 0), "double": (1, 0, 0), "double_per": (1, 1, 0), "double_dueling": (1, 0, 1),
         "double_per_dueling": (1, 1, 1)}
ALL_DONE, USER_QUIT, GAME_ERROR, NO_CANDIDATE, PLAN_STOP, OTHER = 0, 2, 3, 4, 5, 1


class Paths:
    def __init__(self, base=HERE):
        self.base = base
        self.plan = os.path.join(base, "tune_plan.json")
        self.root = os.path.join(base, "runs_tune")
        self.log = os.path.join(self.root, "auto_log.txt")
        self.status = os.path.join(self.root, "AUTO_STATUS.json")


def log(P, msg):
    line = "[%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    os.makedirs(P.root, exist_ok=True)
    with open(P.log, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_plan(P):
    with open(P.plan, encoding="utf-8") as f:
        return json.load(f)


def run_dir(P, plan, cand, seed):
    return os.path.join(P.root, "%s_%gx%s" % (plan["config"], float(plan["speed"]), cand["name"]), "seed%d" % seed)


def train_argv(plan, cand, seed, d):
    dbl, per, duel = FLAGS[plan["config"]]
    return ["train_ablation.py", "--run-dir", d, "--double", str(dbl), "--per", str(per), "--dueling", str(duel),
            "--seed", str(seed), "--max-steps", str(cand.get("steps", plan["steps"])),
            "--game-speed", str(plan["speed"]), "--expect-player-hp", str(plan["expect_player_hp"]),
            "--keep-resume", "--run-label", "auto %s seed%d" % (cand["name"].lstrip("_") or "base", seed),
            "--queue-pos", "auto"] + [str(a) for a in cand.get("args", [])]


def eval_argv(plan, d, best):
    a = ["evaluate.py", "--run-dir", d, "--episodes", str(plan["eval_episodes"]),
         "--expect-player-hp", str(plan["expect_player_hp"])]
    return a + (["--checkpoint", "best.pt", "--tag", "best"] if best else [])


def eval_result(d, best):
    """(wins, finished episodes, mean boss HP fraction left) of a finished eval, else None."""
    if not os.path.exists(os.path.join(d, "EVAL_BEST_DONE" if best else "EVAL_DONE")):
        return None
    with open(os.path.join(d, "eval_best.csv" if best else "eval.csv"), newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("outcome") in ("win", "loss")]
    fr = [float(r["boss_hp_frac_end"]) for r in rows]
    return (sum(r["outcome"] == "win" for r in rows), len(rows), round(sum(fr) / len(fr), 4) if fr else None)


def run_state(d):
    """'todo' | 'trained' (needs eval) | 'done'."""
    if not os.path.exists(os.path.join(d, "DONE")):
        return "todo"
    final_done = os.path.exists(os.path.join(d, "EVAL_DONE"))
    best_done = os.path.exists(os.path.join(d, "EVAL_BEST_DONE")) or not os.path.exists(os.path.join(d, "best.pt"))
    return "done" if final_done and best_done else "trained"


def trained_steps(d):
    try:
        with open(os.path.join(d, "summary.json")) as f:
            return int(json.load(f)["global_step"])
    except Exception:
        return None


def target_steps(plan, cand):
    return int(cand.get("steps", plan["steps"]))


def needs_extension(plan, cand, d):
    """Evaluated, not passed, and trained for fewer steps than the candidate now asks for."""
    if run_state(d) != "done" or wins_of(d)[0] >= plan["pass_wins"]:
        return False
    n = trained_steps(d)
    return n is not None and n < target_steps(plan, cand)


def archive_for_extension(P, d):
    """Move the finished result aside (DONE, summary, final.pt, evals) so the run can train on."""
    n = trained_steps(d)
    arc = os.path.join(d, "at_%dk" % round(n / 1000.0))
    k = 2
    while os.path.exists(arc):
        arc = os.path.join(d, "at_%dk_%d" % (round(n / 1000.0), k))
        k += 1
    os.makedirs(arc)
    for name in os.listdir(d):
        src = os.path.join(d, name)
        if os.path.isfile(src) and (name in ("DONE", "summary.json", "final.pt") or name.lower().startswith("eval")):
            shutil.move(src, os.path.join(arc, name))
    for name in ("best.pt", "config.json"):  # best.pt stays: training keeps improving it
        if os.path.exists(os.path.join(d, name)):
            shutil.copy2(os.path.join(d, name), os.path.join(arc, name))
    frames = glob.glob(os.path.join(d, "damage_frames", "eval_*"))
    if frames:
        os.makedirs(os.path.join(arc, "damage_frames"))
        for f in frames:
            shutil.move(f, os.path.join(arc, "damage_frames", os.path.basename(f)))
    log(P, "extending %s: result at %s steps moved to %s" % (d, n, arc))
    return arc


def archived_results(d):
    out = []
    for arc in sorted(glob.glob(os.path.join(d, "at_*k*"))):
        w, rs = wins_of(arc)
        out.append(dict(at=os.path.basename(arc), steps=trained_steps(arc),
                        evals=[dict(zip(("wins", "n", "boss_left"), r)) for r in rs]))
    return out


def wins_of(d):
    rs = [r for r in (eval_result(d, False), eval_result(d, True)) if r]
    return max([r[0] for r in rs], default=0), rs


def default_runner(argv, done_file, P):
    log(P, "RUN %s %s" % (os.path.basename(sys.executable), " ".join(argv)))
    t0 = time.time()
    code = subprocess.call([sys.executable] + argv, cwd=P.base)
    if code != 0 and done_file and os.path.exists(done_file):
        code = 0  # crashed while exiting (e.g. 0xC000041D) after everything was saved
    log(P, "exit %d after %.1f min" % (code, (time.time() - t0) / 60))
    return code


def train_and_eval(P, plan, cand, seed, runner):
    d = run_dir(P, plan, cand, seed)
    if run_state(d) == "todo":
        code = runner(train_argv(plan, cand, seed, d), os.path.join(d, "DONE"), P)
        if code != 0 or not os.path.exists(os.path.join(d, "DONE")):
            return code or OTHER
    if not os.path.exists(os.path.join(d, "EVAL_DONE")):
        code = runner(eval_argv(plan, d, False), os.path.join(d, "EVAL_DONE"), P)
        if code != 0:
            return code
    if os.path.exists(os.path.join(d, "best.pt")) and not os.path.exists(os.path.join(d, "EVAL_BEST_DONE")):
        code = runner(eval_argv(plan, d, True), os.path.join(d, "EVAL_BEST_DONE"), P)
        if code != 0:
            return code
    return 0


def summarize(P, plan):
    out = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), pass_wins=plan["pass_wins"], candidates=[], seeds=[])
    passed = None
    for c in plan["candidates"]:
        d = run_dir(P, plan, c, plan.get("tune_seed", 0))
        st = run_state(d)
        w, rs = wins_of(d)
        ok = st == "done" and w >= plan["pass_wins"]
        if needs_extension(plan, c, d):
            st = "to extend"
        out["candidates"].append(dict(name=c["name"], state=st, skip=bool(c.get("skip")), passed=ok,
                                      steps_trained=trained_steps(d), steps=target_steps(plan, c),
                                      evals=[dict(zip(("wins", "n", "boss_left"), r)) for r in rs],
                                      earlier=archived_results(d), args=c.get("args", [])))
        if ok and passed is None and not c.get("skip"):
            passed = c
    if passed:
        out["passed"] = passed["name"]
        for s in plan.get("seeds_after_pass", []):
            d = run_dir(P, plan, passed, s)
            w, rs = wins_of(d)
            out["seeds"].append(dict(seed=s, state=run_state(d), evals=[dict(zip(("wins", "n", "boss_left"), r)) for r in rs]))
    return out, passed


def write_status(P, plan, extra=None):
    st, passed = summarize(P, plan)
    if extra:
        st.update(extra)
    os.makedirs(P.root, exist_ok=True)
    with open(P.status, "w", encoding="utf-8") as f:
        json.dump(st, f, indent=2)
    return st, passed


def main(argv=None, runner=None, P=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--status", action="store_true", help="print the status and exit")
    args = ap.parse_args(argv)
    P = P or Paths()
    runner = runner or default_runner
    if args.status:
        st, _ = write_status(P, load_plan(P))
        print(json.dumps(st, indent=2))
        return 0
    log(P, "auto_tune started")
    while True:
        plan = load_plan(P)  # re-read every time: the plan may have been edited meanwhile
        st, passed = write_status(P, plan)
        if passed is None:
            # finish a candidate that is half-way first (trained, eval missing), else the next new one
            todo = [c for c in plan["candidates"] if not c.get("skip")
                    and (run_state(run_dir(P, plan, c, plan.get("tune_seed", 0))) != "done"
                         or needs_extension(plan, c, run_dir(P, plan, c, plan.get("tune_seed", 0))))]
            if not todo:
                log(P, "no candidate passed (%d wins needed) and none is left: add candidates to %s"
                    % (plan["pass_wins"], os.path.basename(P.plan)))
                write_status(P, plan, dict(result="no candidate left"))
                return NO_CANDIDATE
            cand, seed = todo[0], plan.get("tune_seed", 0)
            what = "candidate %s (%s)" % (cand["name"], cand.get("note", ""))
        else:
            todo = [s for s in plan.get("seeds_after_pass", []) if run_state(run_dir(P, plan, passed, s)) != "done"]
            if not todo:
                log(P, "ALL DONE: %s passed and seeds %s are trained + eval'd" % (passed["name"], plan.get("seeds_after_pass")))
                write_status(P, plan, dict(result="all done"))
                return ALL_DONE
            cand, seed = passed, todo[0]
            what = "seed %d with the passing settings %s" % (seed, passed["name"])
        d = run_dir(P, plan, cand, seed)
        extend = passed is None and needs_extension(plan, cand, d)
        if plan.get("stop") and (run_state(d) == "todo" or extend):
            log(P, "plan says stop: not starting %s" % what)
            write_status(P, plan, dict(result="stopped by plan"))
            return PLAN_STOP
        log(P, "next: %s -> %s [%s]" % (what, d, "extend %s -> %d steps" % (trained_steps(d), target_steps(plan, cand))
                                           if extend else run_state(d)))
        if extend:
            archive_for_extension(P, d)
        code = train_and_eval(P, plan, cand, seed, runner)
        if code != 0:
            log(P, "stopping (exit %d: 2 = q, 3 = game / RunGuard error). Run RUN_paper.bat again to continue" % code)
            write_status(P, plan, dict(result="stopped, exit %d" % code))
            return code
        w, rs = wins_of(d)
        log(P, "%s finished: evals (wins, n, boss left) %s -> %s" % (
            what, rs, "PASS" if w >= plan["pass_wins"] else "not enough wins"))


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)
