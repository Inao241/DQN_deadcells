"""Run the whole ablation unattended: every config x seed, train then evaluate.

    python run_experiments.py --plan                      # just print the queue
    python run_experiments.py --max-steps 80000 --seeds 0 1 2
    python run_experiments.py --configs dqn double --seeds 0

Order is seed-major (all configs for seed 0, then seed 1, ...), so if you run
out of time you still have a complete comparison for the seeds that finished.
Finished runs (DONE + EVAL_DONE) are skipped, so just re-run after a crash.
The queue stops if a run is quit with q or hits a game error. Re-running continues:
an unfinished evaluation resumes from the episodes it already has, and an unfinished
training run continues from its resume.pt (saved on q / game errors, and every 20
episodes in case the process is killed). p pauses without stopping the queue.
Must run in the conda env "DQN" (RUN_paper.bat activates it); keep the monitor on and the
screen unlocked the whole time - screen capture stops otherwise.
"""
import argparse
import json
import os
import subprocess
import sys
import time

CONFIGS = {
    # name:                (double, per, dueling)
    "dqn":                 (0, 0, 0),
    "double":              (1, 0, 0),
    "dqn_per":             (0, 1, 0),   # 2026-11-28: with dqn/double/double_per a 2x2 Double x PER design
    "double_per":          (1, 1, 0),
    "double_dueling":      (1, 0, 1),
    "double_per_dueling":  (1, 1, 1),
}
DEFAULT_CONFIGS = ["dqn", "double", "double_per", "double_per_dueling"]


# same as ablation_common.list_snapshots / snapshot_tag (not imported: --plan works without torch)
def _step_label(k):
    return "%dk" % (k // 1000) if k % 1000 == 0 else "%d" % k


def snapshot_list(run_dir):
    d = os.path.join(run_dir, "snapshots")
    out = []
    if os.path.isdir(d):
        for name in os.listdir(d):
            if name.startswith("step_") and name.endswith(".pt"):
                s = name[5:-3]
                try:
                    out.append((int(s[:-1]) * 1000 if s.endswith("k") else int(s), os.path.join(d, name)))
                except ValueError:
                    pass
    return sorted(out)


def snapshot_tag(k_steps):
    return "s" + _step_label(k_steps)


def log(msg, root):
    line = "[%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line)
    with open(os.path.join(root, "queue_log.txt"), "a") as f:
        f.write(line + "\n")


def speed_mismatches(queue, root, speed):
    """Runs in this queue that were started at another game speed. The speed changes the
    environment (game time per agent step), so one runs/ folder must hold one speed only."""
    bad = []
    for name, _, seed in queue:
        d = os.path.join(root, name, "seed%d" % seed)
        for fn in ("config.json", "eval_meta.json"):
            try:
                with open(os.path.join(d, fn)) as f:
                    s = json.load(f).get("game_speed")
            except (OSError, ValueError, AttributeError):
                continue
            if s is not None and float(s) != float(speed):
                bad.append("%s (%s: game_speed %s)" % (d, fn, s))
    return bad


BACKEND_ARGS = []  # --backend / --mod-port, passed on to every train / eval command


def run(cmd, root, marker):
    """Run one step. `marker` (DONE / EVAL_DONE) is only written when the step really
    finished, so a crash while Python shuts down afterwards does not stop the queue."""
    if cmd[1] in ("train_ablation.py", "evaluate.py"):
        cmd = cmd + BACKEND_ARGS
    log("RUN " + " ".join(cmd), root)
    t0 = time.time()
    code = subprocess.call(cmd)
    log("exit %d after %.1f min" % (code, (time.time() - t0) / 60), root)
    if code != 0 and os.path.exists(marker):
        log("%s was written, so the run finished; treating exit %d as success" % (os.path.basename(marker), code), root)
        code = 0
    return code


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS, choices=list(CONFIGS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--max-steps", type=int, default=80000)
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--eval-best", type=int, default=0, choices=[0, 1],
                   help="1 = after the final.pt eval also evaluate best.pt (eval_best.csv, EVAL_BEST_DONE); "
                        "finished runs without it get it on the next start")
    p.add_argument("--eval-snapshots", type=int, default=0,
                   help="K > 0: also evaluate the last K policy snapshots before the end (snapshots/step_<k>k.pt "
                        "written by train_ablation.py --snapshot-every) -> eval_s<k>k.csv, EVAL_S<k>K_DONE; "
                        "runs without snapshots (trained before they existed) are left as they are")
    p.add_argument("--snapshot-episodes", type=int, default=10, help="episodes per snapshot eval")
    p.add_argument("--random-baseline", type=int, default=1, help="also evaluate a random agent once (1/0)")
    p.add_argument("--random-last", type=int, default=0, choices=[0, 1],
                   help="1 = put the random baseline eval at the END of the queue instead of first")
    p.add_argument("--game-speed", type=float, default=2.0, help="0 = don't touch (e.g. using Cheat Engine)")
    p.add_argument("--runs-root", default="runs")
    p.add_argument("--backend", default="screen", choices=["screen", "mod"],
                   help="mod = lockstep env via the RLBridge mod (game started with dcmod/rebuild_and_launch.ps1)")
    p.add_argument("--mod-port", type=int, default=5555)
    p.add_argument("--plan", action="store_true", help="print the queue and exit")
    p.add_argument("--expect-player-hp", type=int, default=0,
                   help="player max HP every episode must start with, e.g. 15482 (0 = each run checks against its own first episode)")
    p.add_argument("--extra", default="", help='extra args passed to train_ablation.py, e.g. "--damage-frame-prob 0.05"')
    args = p.parse_args()
    BACKEND_ARGS[:] = ["--backend", args.backend, "--mod-port", str(args.mod_port)]
    os.chdir(os.path.dirname(os.path.abspath(__file__)))  # paths below are relative to this folder
    os.makedirs(args.runs_root, exist_ok=True)
    py = sys.executable
    if not args.plan:
        import ablation_common as C  # imported here: --plan works without torch
        C.require_dqn_env()  # every run must use the same torch / dxcam versions
    title = (lambda text: C.set_console_title(text)) if not args.plan else (lambda text: None)

    queue = []
    for seed in args.seeds:
        for name in args.configs:
            queue.append((name, CONFIGS[name], seed))
    if args.random_baseline:
        queue.insert(len(queue) if args.random_last else 0, ("random", None, 0))

    def snapshots_to_eval(d):
        """[(k_steps, path)]: the last --eval-snapshots snapshots of a finished run."""
        if args.eval_snapshots <= 0 or not os.path.exists(os.path.join(d, "DONE")):
            return []
        return [(k, p) for k, p in snapshot_list(d) if k < args.max_steps][-args.eval_snapshots:]

    def snap_done(d, k):
        return os.path.exists(os.path.join(d, "EVAL_%s_DONE" % snapshot_tag(k).upper()))

    def run_done(name, seed):
        d = os.path.join(args.runs_root, name, "seed%d" % seed)
        best = args.eval_best and name != "random" and os.path.exists(os.path.join(d, "best.pt"))
        return (os.path.exists(os.path.join(d, "EVAL_DONE"))
                and (not best or os.path.exists(os.path.join(d, "EVAL_BEST_DONE")))
                and all(snap_done(d, k) for k, _ in snapshots_to_eval(d)))

    mism = speed_mismatches(queue, args.runs_root, args.game_speed)
    if args.plan:
        for m in mism:
            print("WARNING: not %gx: %s" % (args.game_speed, m))
        for i, (name, flags, seed) in enumerate(queue):
            d = os.path.join(args.runs_root, name, "seed%d" % seed)
            if run_done(name, seed):
                state = "done"
            elif os.path.exists(os.path.join(d, "EVAL_DONE")):
                state = "todo (best.pt / snapshot evals)"
            else:
                state = "todo"
            print("%2d/%d  %-22s seed %d  %s" % (i + 1, len(queue), name, seed, state))
        return 0

    if mism:
        log("stopping: --game-speed %g but these runs used another speed (use another --runs-root): %s"
            % (args.game_speed, "; ".join(mism)), args.runs_root)
        return 6
    n_done = sum(run_done(n, s) for n, _, s in queue)
    log("queue: %d runs, %d already done" % (len(queue), n_done), args.runs_root)
    for i, (name, flags, seed) in enumerate(queue):
        d = os.path.join(args.runs_root, name, "seed%d" % seed)
        pos = "%d/%d" % (i + 1, len(queue))  # 1-based position in the whole queue (done runs included)
        if name == "random":
            if not os.path.exists(os.path.join(d, "EVAL_DONE")):
                title("[%s random seed%d] eval" % (pos, seed))
                code = run([py, "evaluate.py", "--random", "--run-dir", d, "--seed", str(seed),
                            "--episodes", str(args.eval_episodes), "--game-speed", str(args.game_speed),
                            "--expect-player-hp", str(args.expect_player_hp)], args.runs_root,
                           os.path.join(d, "EVAL_DONE"))
                if code != 0:
                    log("stopping queue", args.runs_root)
                    return code
            continue
        if not os.path.exists(os.path.join(d, "DONE")):
            double, per, dueling = flags
            cmd = [py, "train_ablation.py", "--run-dir", d, "--seed", str(seed),
                   "--double", str(double), "--per", str(per), "--dueling", str(dueling),
                   "--max-steps", str(args.max_steps), "--game-speed", str(args.game_speed),
                   "--expect-player-hp", str(args.expect_player_hp), "--queue-pos", pos] + args.extra.split()
            code = run(cmd, args.runs_root, os.path.join(d, "DONE"))
            if code != 0:
                log("stopping queue (fix the game, then re-run the same command)", args.runs_root)
                return code
        if not os.path.exists(os.path.join(d, "EVAL_DONE")):
            title("[%s %s seed%d] eval" % (pos, name, seed))
            code = run([py, "evaluate.py", "--run-dir", d, "--episodes", str(args.eval_episodes),
                        "--game-speed", str(args.game_speed), "--expect-player-hp", str(args.expect_player_hp)],
                       args.runs_root, os.path.join(d, "EVAL_DONE"))
            if code != 0:
                log("stopping queue", args.runs_root)
                return code
        if args.eval_best and not os.path.exists(os.path.join(d, "EVAL_BEST_DONE"))                 and not os.path.exists(os.path.join(d, "best.pt")):
            log("no best.pt in %s: skipping its best.pt eval" % d, args.runs_root)
        elif args.eval_best and not os.path.exists(os.path.join(d, "EVAL_BEST_DONE")):
            title("[%s %s seed%d] eval best.pt" % (pos, name, seed))
            code = run([py, "evaluate.py", "--run-dir", d, "--checkpoint", "best.pt", "--tag", "best",
                        "--episodes", str(args.eval_episodes),
                        "--game-speed", str(args.game_speed), "--expect-player-hp", str(args.expect_player_hp)],
                       args.runs_root, os.path.join(d, "EVAL_BEST_DONE"))
            if code != 0:
                log("stopping queue", args.runs_root)
                return code
        for k, path in snapshots_to_eval(d):
            if snap_done(d, k):
                continue
            tag = snapshot_tag(k)
            title("[%s %s seed%d] eval snapshot %s" % (pos, name, seed, tag))
            code = run([py, "evaluate.py", "--run-dir", d, "--checkpoint", os.path.relpath(path, d), "--tag", tag,
                        "--episodes", str(args.snapshot_episodes),
                        "--game-speed", str(args.game_speed), "--expect-player-hp", str(args.expect_player_hp)],
                       args.runs_root, os.path.join(d, "EVAL_%s_DONE" % tag.upper()))
            if code != 0:
                log("stopping queue", args.runs_root)
                return code
    title("experiment queue: ALL DONE")
    log("ALL DONE - now run: python analyze.py && python analyze_damage.py", args.runs_root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
