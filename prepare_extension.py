"""Copy the paper runs to a new root so the normal queue (run_experiments.py) continues them to a
longer budget (2026-11-24: 150k -> 180k, runs_paper -> runs_paper_180k).

    python prepare_extension.py --plan
    python prepare_extension.py --src runs_paper --dst runs_paper_180k --from-steps 150000 ^
        --game-speed 3 --expect-player-hp 15482 "--extra=<PAPER_ARGS of RUN_paper.bat>"

The source root is only read: it stays the archive of the shorter budget.
Per run (<config>/seed<k>):
  finished (DONE at --from-steps, resume.pt kept by --keep-resume):
      copied; then DONE -> DONE_150k, summary.json -> summary_150k.json, config.json also as
      config_150k.json, final.pt -> final_150k.pt, every eval file -> eval_150k/ (frames to
      eval_150k/damage_frames). final_150k.pt also becomes the 150k policy snapshot
      (snapshots/step_150k.pt) and its 20-episode eval becomes that snapshot's eval
      (eval_s150k.csv ..., EVAL_S150K_DONE), so the queue does not evaluate it again.
      Without DONE the queue's train_ablation.py call resumes from resume.pt up to the new budget.
  unfinished: copied as it is (the queue resumes it).
Each run's config.json is checked against the hyperparameters the queue will pass (the
resume check, ablation_common.RESUME_KEYS): a mismatch would make the trainer start that run
over, so nothing is copied if any run differs. Safe to run again: runs with COPY_OK are skipped.
"""
import argparse
import glob
import json
import os
import shutil
import sys
import time

from run_experiments import CONFIGS

COPY_OK = "COPY_OK"


def read_json(path):
    with open(path) as f:
        return json.load(f)


def label(steps):
    """150000 -> "150k", 400 -> "400" (= ablation_common.step_label, so the 150k snapshot is step_150k.pt)."""
    return "%dk" % (steps // 1000) if steps % 1000 == 0 else "%d" % steps


def queue_cfg(train_ablation, d, name, seed, args):
    """The config train_ablation.py builds from run_experiments.py's command for this run."""
    double, per, dueling = CONFIGS[name]
    argv = ["--run-dir", d, "--seed", str(seed), "--double", str(double), "--per", str(per),
            "--dueling", str(dueling), "--max-steps", "999999", "--game-speed", str(args.game_speed),
            "--expect-player-hp", str(args.expect_player_hp)] + args.extra.split()
    a = train_ablation.build_parser().parse_args(argv)
    return {k.replace("-", "_"): v for k, v in vars(a).items()}


def snapshot_names(tag):
    return {"eval.csv": "eval_%s.csv" % tag, "eval_damage_events.csv": "eval_%s_damage_events.csv" % tag,
            "eval_meta.json": "eval_%s_meta.json" % tag, "eval_steps.csv": "eval_%s_steps.csv" % tag,
            "eval_boss_hits.csv": "eval_%s_boss_hits.csv" % tag, "EVAL_DONE": "EVAL_%s_DONE" % tag.upper()}


def convert_finished(tmp, from_steps):
    lab = label(from_steps)
    for name, new in (("DONE", "DONE_" + lab), ("summary.json", "summary_%s.json" % lab),
                      ("final.pt", "final_%s.pt" % lab)):
        os.replace(os.path.join(tmp, name), os.path.join(tmp, new))
    shutil.copy(os.path.join(tmp, "config.json"), os.path.join(tmp, "config_%s.json" % lab))
    ev = os.path.join(tmp, "eval_" + lab)
    os.makedirs(ev, exist_ok=True)
    for name in os.listdir(tmp):
        if os.path.isfile(os.path.join(tmp, name)) and name.lower().startswith("eval"):
            os.replace(os.path.join(tmp, name), os.path.join(ev, name))
    frames = os.path.join(tmp, "damage_frames")
    if os.path.isdir(frames):
        os.makedirs(os.path.join(ev, "damage_frames"), exist_ok=True)
        for p in glob.glob(os.path.join(frames, "eval_*")):
            os.replace(p, os.path.join(ev, "damage_frames", os.path.basename(p)))
    # the old final.pt = the policy snapshot at from_steps, its finished eval = that snapshot's eval
    snaps = os.path.join(tmp, "snapshots")
    os.makedirs(snaps, exist_ok=True)
    shutil.copy(os.path.join(tmp, "final_%s.pt" % lab), os.path.join(snaps, "step_%s.pt" % lab))
    if os.path.exists(os.path.join(ev, "EVAL_DONE")):
        for old, new in snapshot_names("s" + lab).items():
            if os.path.exists(os.path.join(ev, old)):
                shutil.copy(os.path.join(ev, old), os.path.join(tmp, new))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", default="runs_paper")
    p.add_argument("--dst", default="runs_paper_180k")
    p.add_argument("--from-steps", type=int, default=150000, help="budget the finished source runs were trained to")
    p.add_argument("--game-speed", type=float, default=3.0)
    p.add_argument("--expect-player-hp", type=int, default=15482)
    p.add_argument("--extra", default="", help="the --extra of run_experiments.py (RUN_paper.bat PAPER_ARGS)")
    p.add_argument("--plan", action="store_true")
    args = p.parse_args(argv)
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    runs = []
    for d in sorted(glob.glob(os.path.join(args.src, "*", "seed*"))):
        name, seed = os.path.basename(os.path.dirname(d)), int(os.path.basename(d)[4:])
        if name not in CONFIGS or "_incomplete_" in d:
            continue
        runs.append((name, seed, d, os.path.join(args.dst, name, "seed%d" % seed)))

    import train_ablation
    import ablation_common as C
    problems = []
    for name, seed, src, dst in runs:
        if os.path.exists(os.path.join(dst, COPY_OK)):
            continue
        cfg = queue_cfg(train_ablation, dst, name, seed, args)
        old = read_json(os.path.join(src, "config.json"))
        diff = C.resume_diff(old, cfg)
        if diff:
            problems.append("%s: settings differ from the queue's (%s)" % (src, ", ".join(
                "%s %r -> %r" % (k, old.get(k), cfg.get(k)) for k in diff)))
        if os.path.exists(os.path.join(src, "DONE")):
            if not os.path.exists(os.path.join(src, "resume.pt")):
                problems.append("%s: finished without resume.pt (cannot be continued)" % src)
            elif read_json(os.path.join(src, "resume.json")).get("stop_reason") != "budget":
                problems.append("%s: resume.pt is not the final state" % src)
            elif read_json(os.path.join(src, "summary.json")).get("global_step", 0) < args.from_steps:
                problems.append("%s: DONE before %d steps" % (src, args.from_steps))
    for name, seed, src, dst in runs:
        state = ("copied" if os.path.exists(os.path.join(dst, COPY_OK)) else
                 "finished -> continue to the new budget" if os.path.exists(os.path.join(src, "DONE")) else
                 "unfinished -> copy as it is")
        print("%-22s seed %d  %s" % (name, seed, state))
    if problems:
        print("\nNOTHING COPIED:\n  " + "\n  ".join(problems))
        return 1
    if args.plan:
        return 0

    for name, seed, src, dst in runs:
        if os.path.exists(os.path.join(dst, COPY_OK)):
            continue
        tmp = dst.rstrip("/\\") + "_copying"
        for leftover in (tmp, dst):
            if os.path.exists(leftover):
                moved = "%s_broken_copy_%s" % (leftover.rstrip("/\\"), time.strftime("%Y%m%d-%H%M%S"))
                os.rename(leftover, moved)
                print("half-finished copy moved to", moved)
        os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
        t0 = time.time()
        shutil.copytree(src, tmp)
        finished = os.path.exists(os.path.join(tmp, "DONE"))
        if finished:
            convert_finished(tmp, args.from_steps)
        with open(os.path.join(tmp, COPY_OK), "w") as f:
            json.dump(dict(source=os.path.abspath(src), from_steps=args.from_steps if finished else None,
                           time=time.strftime("%Y-%m-%d %H:%M:%S")), f, indent=2)
        os.rename(tmp, dst)
        print("copied %s -> %s%s (%.0f s)" % (src, dst, ", %s results set aside" % label(args.from_steps)
                                             if finished else "", time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
