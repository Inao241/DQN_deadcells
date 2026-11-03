"""Extend finished ablation runs (80k) to a longer budget (default 150k), then evaluate.

    python extend_runs.py --plan
    python extend_runs.py --configs double_per --seeds 1 2 --max-steps 150000

For every config x seed, runs/<config>/seed<k> must be finished (DONE) and have resume.pt
(trained with --keep-resume: seed 1 and 2 runs; the seed 0 runs predate it). It is COPIED to
runs_long/<config>/seed<k>; the 80k ablation folder is never changed. In the copy the 80k
results stay next to the new ones: DONE_80k, summary_80k.json, config_80k.json, final_80k.pt and
eval_80k/ (the 80k eval incl. its frames). Training then continues from resume.pt to
--max-steps (the same trajectory, so steps 0-80k are identical to the ablation run) and the
result is evaluated like the ablation (20 greedy episodes, final.pt -> eval.csv), then once more
with best.pt (the checkpoint with the best 20-episode training return; --best-eval 0 skips it)
-> eval_best.csv / EVAL_BEST_DONE.

Re-run the same command after q / a crash: finished parts are skipped, training continues from
resume.pt and the eval from eval.csv. Log: runs_long/queue_log.txt.
Must run in the conda env "DQN" (activate it first).
"""
import argparse
import glob
import json
import os
import shutil
import sys
import time

from run_experiments import CONFIGS, log, run

# = ablation_common.LEGACY_CONFIG (not imported: ablation_common needs torch, this script does not)
LEGACY_CONFIG = {"reward": "orig", "reward_lambda": 1.0, "reward_win_bonus": 0.0,
                 "enrage_start_prob": 0.0, "enrage_start_frac": 0.31}

COPY_OK = "COPY_OK"
BEST_TAG = "best"
# hyperparameters that must match resume.pt (= ablation_common.RESUME_KEYS) + the RunGuard player HP
PASS_KEYS = ("double", "per", "dueling", "seed", "max_episode_steps", "batch_size", "gamma",
             "eps_start", "eps_end", "eps_decay", "beta_start", "beta_end", "beta_decay", "tau", "lr",
             "min_prob", "alpha", "capacity", "train_every", "best_window", "game_speed", "expect_player_hp",
             "reward", "reward_lambda", "reward_win_bonus", "enrage_start_prob", "enrage_start_frac")


def read_json(path):
    with open(path) as f:
        return json.load(f)


def check_source(src):
    """None if src can be extended, else the reason."""
    if not os.path.exists(os.path.join(src, "DONE")):
        return "not finished (no DONE)"
    if not os.path.exists(os.path.join(src, "resume.pt")):
        return "no resume.pt (trained before --keep-resume; can only be retrained from scratch)"
    try:
        info = read_json(os.path.join(src, "resume.json"))
    except Exception as e:
        return "resume.json unreadable (%s)" % e
    if info.get("stop_reason") != "budget":
        return "resume.pt is not the final state (stop_reason %r)" % info.get("stop_reason")
    return None


def _move(path, dest_dir):
    os.makedirs(dest_dir, exist_ok=True)
    os.replace(path, os.path.join(dest_dir, os.path.basename(path)))


def prepare_copy(src, dst, say=print):
    """Copy src to dst and set the 80k results aside. Safe to call again (does nothing once
    COPY_OK exists); a half-finished copy from a crash is moved aside and redone."""
    if os.path.exists(os.path.join(dst, COPY_OK)):
        return False
    stamp = time.strftime("%Y%m%d-%H%M%S")
    tmp = dst.rstrip("/\\") + "_copying"
    for leftover in (tmp, dst):
        if os.path.exists(leftover):
            moved = "%s_broken_copy_%s" % (leftover.rstrip("/\\"), stamp)
            os.rename(leftover, moved)
            say("half-finished copy moved to %s" % moved)
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    t0 = time.time()
    shutil.copytree(src, tmp)
    # the 80k results, renamed so the extended run cannot overwrite or resume from them
    for name, new in (("DONE", "DONE_80k"), ("summary.json", "summary_80k.json"), ("final.pt", "final_80k.pt")):
        if os.path.exists(os.path.join(tmp, name)):
            os.replace(os.path.join(tmp, name), os.path.join(tmp, new))
    shutil.copy(os.path.join(tmp, "config.json"), os.path.join(tmp, "config_80k.json"))
    ev = os.path.join(tmp, "eval_80k")
    for name in os.listdir(tmp):  # eval.csv, eval_best.csv, EVAL_DONE, *.old_<time> backups, ...
        if os.path.isfile(os.path.join(tmp, name)) and name.lower().startswith("eval"):
            _move(os.path.join(tmp, name), ev)
    frames = os.path.join(tmp, "damage_frames")
    if os.path.isdir(frames):
        for p in glob.glob(os.path.join(frames, "eval_*")):  # eval_*.png and eval_old_<time>/
            _move(p, os.path.join(ev, "damage_frames"))
    with open(os.path.join(tmp, COPY_OK), "w") as f:
        json.dump(dict(source=os.path.abspath(src), time=time.strftime("%Y-%m-%d %H:%M:%S")), f, indent=2)
    os.rename(tmp, dst)
    say("copied %s -> %s (%.0f s)" % (src, dst, time.time() - t0))
    return True


def train_argv(dst, max_steps, label="", pos=""):
    """train_ablation.py arguments continuing dst from resume.pt to max_steps. Hyperparameters
    come from the run's own config, so they always match resume.pt; --must-resume makes the
    trainer exit (code 5, folder untouched) instead of starting over if they somehow do not."""
    cfg = read_json(os.path.join(dst, "config_80k.json"))
    argv = ["--run-dir", dst, "--max-steps", str(max_steps), "--keep-resume", "--must-resume"]
    for k in PASS_KEYS:
        v = cfg.get(k, LEGACY_CONFIG.get(k))  # runs older than the reward keys used reward "orig"
        if v is not None:
            argv += ["--" + k.replace("_", "-"), str(v)]
    if label:
        argv += ["--run-label", label]
    if pos:
        argv += ["--queue-pos", pos]
    return argv


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--configs", nargs="+", default=["double_per"], choices=list(CONFIGS))
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2])
    p.add_argument("--max-steps", type=int, default=150000)
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--best-eval", type=int, default=1, choices=[0, 1],
                   help="also evaluate best.pt after final.pt (eval_best.csv); 1 = yes")
    p.add_argument("--runs-root", default="runs", help="the finished ablation runs (read only)")
    p.add_argument("--out-root", default="runs_long")
    p.add_argument("--plan", action="store_true", help="print what would run and exit")
    args = p.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(args.out_root, exist_ok=True)
    py = sys.executable

    jobs = [(c, s, os.path.join(args.runs_root, c, "seed%d" % s), os.path.join(args.out_root, c, "seed%d" % s))
            for s in args.seeds for c in args.configs]
    problems = []
    for i, (c, s, src, dst) in enumerate(jobs):
        trained = os.path.exists(os.path.join(dst, "DONE"))
        ev_final = os.path.exists(os.path.join(dst, "EVAL_DONE"))
        ev_best = os.path.exists(os.path.join(dst, "EVAL_BEST_DONE")) or not args.best_eval
        why = None if os.path.exists(os.path.join(dst, COPY_OK)) else check_source(src)
        if trained and ev_final and ev_best:
            status = "done"
        elif trained and ev_final:
            status = "train + final.pt eval done, best.pt eval todo"
        elif trained:
            status = "train done, eval todo"
        else:
            status = "todo" if why is None else "CANNOT: " + why
        if why:
            problems.append("%s: %s" % (src, why))
        if args.plan:
            print("%d/%d  %-20s seed %d -> %dk  %s" % (i + 1, len(jobs), c, s, args.max_steps // 1000, status))
    if args.plan:
        return 0
    import ablation_common as C
    C.require_dqn_env()
    if problems:  # check everything before starting anything
        for x in problems:
            log("cannot extend " + x, args.out_root)
        log("nothing started", args.out_root)
        return 1

    log("extend: %d runs to %d steps -> %s" % (len(jobs), args.max_steps, args.out_root), args.out_root)
    for i, (c, s, src, dst) in enumerate(jobs):
        pos = "ext %d/%d" % (i + 1, len(jobs))
        label = "%s seed%d ->%dk" % (c, s, args.max_steps // 1000)
        prepare_copy(src, dst, say=lambda m: log(m, args.out_root))
        if not os.path.exists(os.path.join(dst, "DONE")):
            C.set_console_title("[%s %s] train" % (pos, label))
            code = run([py, "train_ablation.py"] + train_argv(dst, args.max_steps, label, pos),
                       args.out_root, os.path.join(dst, "DONE"))
            if code != 0:
                log("stopping (exit %d; 5 = could not resume). Fix it, then re-run the same command" % code, args.out_root)
                return code
        summ = read_json(os.path.join(dst, "summary.json"))
        if summ.get("global_step", 0) < args.max_steps:
            log("%s: DONE but only %s steps (< %d) - stopping" % (dst, summ.get("global_step"), args.max_steps), args.out_root)
            return 1
        if not os.path.exists(os.path.join(dst, "EVAL_DONE")):
            C.set_console_title("[%s %s] eval" % (pos, label))
            cfg = read_json(os.path.join(dst, "config.json"))
            code = run([py, "evaluate.py", "--run-dir", dst, "--episodes", str(args.eval_episodes),
                        "--game-speed", str(cfg["game_speed"]), "--expect-player-hp", str(cfg["expect_player_hp"])],
                       args.out_root, os.path.join(dst, "EVAL_DONE"))
            if code != 0:
                log("stopping eval (exit %d), re-run the same command to continue" % code, args.out_root)
                return code
        if args.best_eval and not os.path.exists(os.path.join(dst, "best.pt")):
            log("%s has no best.pt (fewer than --best-window finished episodes?): skipping the best.pt eval" % dst,
                args.out_root)
        elif args.best_eval and not os.path.exists(os.path.join(dst, "EVAL_BEST_DONE")):
            C.set_console_title("[%s %s] eval best.pt" % (pos, label))
            cfg = read_json(os.path.join(dst, "config.json"))
            code = run([py, "evaluate.py", "--run-dir", dst, "--checkpoint", "best.pt", "--tag", BEST_TAG,
                        "--episodes", str(args.eval_episodes), "--game-speed", str(cfg["game_speed"]),
                        "--expect-player-hp", str(cfg["expect_player_hp"])],
                       args.out_root, os.path.join(dst, "EVAL_BEST_DONE"))
            if code != 0:
                log("stopping best.pt eval (exit %d), re-run the same command to continue" % code, args.out_root)
                return code
    C.set_console_title("extend: ALL DONE")
    log("ALL DONE (%s)" % args.out_root, args.out_root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
