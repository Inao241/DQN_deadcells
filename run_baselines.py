"""Run the baseline queue unattended, SEED-MAJOR: seed 0 of every algorithm, then seed 1 of
every algorithm, ... (so a stopped queue leaves complete seeds across all algorithms).

    python run_baselines.py --plan                                  # show the order
    python run_baselines.py --seeds 0 1 2                           # all algorithms
    python run_baselines.py --algos dqn btr ppo --seeds 0 1 2
    python run_baselines.py --algos ppo_tuned --seeds 0 1 2         # a variant (VARIANTS below)
    python run_baselines.py --seeds 0 1 --extra="--mock --budget 3000"   # smoke test

Finished runs (DONE) are skipped, an unfinished one continues from its resume.pt; re-run the
same command after q / a game error. The queue stops at the first run that does not finish
(exit code 2 = q, 3 = game / RunGuard error). Log: <runs-root>/queue_log.txt.
"""
import argparse
import os
import shlex
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ALGOS = ["random", "dqn", "rainbow", "btr", "ppo"]
# Variants: an algorithm with another config, in its own run dir <runs-root>/<variant>/seed<S>.
VARIANTS = {"ppo_tuned": ("ppo", os.path.join("configs", "ppo_tuned.yaml"))}


def plan(algos, seeds):
    return [(a, s) for s in seeds for a in algos]  # seed-major


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algos", nargs="+", default=DEFAULT_ALGOS,
                   help="algorithms (train.py --algo) or variants (%s)" % ", ".join(sorted(VARIANTS)))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--runs-root", default="runs_baselines")
    p.add_argument("--extra", default="", help='extra train.py args, e.g. "--mock --budget 3000"')
    p.add_argument("--plan", action="store_true")
    p.add_argument("--backend", default="screen", choices=["screen", "mod"],
                   help="mod = lockstep env via the RLBridge mod (game started with dcmod/rebuild_and_launch.ps1)")
    p.add_argument("--mod-port", type=int, default=5555)
    a = p.parse_args(argv)
    queue = plan(a.algos, a.seeds)
    for i, (algo, seed) in enumerate(queue, 1):
        done = os.path.exists(os.path.join(a.runs_root, algo, "seed%d" % seed, "DONE"))
        print("%2d/%d  %-8s seed %d%s" % (i, len(queue), algo, seed, "  (DONE, skip)" if done else ""))
    if a.plan:
        return 0
    os.makedirs(a.runs_root, exist_ok=True)
    log = open(os.path.join(a.runs_root, "queue_log.txt"), "a")

    def say(msg):
        line = "%s  %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
        print(line)
        log.write(line + "\n")
        log.flush()

    for i, (algo, seed) in enumerate(queue, 1):
        run_dir = os.path.join(a.runs_root, algo, "seed%d" % seed)
        if os.path.exists(os.path.join(run_dir, "DONE")):
            continue
        base, config = VARIANTS.get(algo, (algo, None))
        cmd = [sys.executable, os.path.join(HERE, "train.py"), "--algo", base, "--seed", str(seed),
               "--runs-root", a.runs_root, "--backend", a.backend, "--mod-port", str(a.mod_port)]
        if config:
            cmd += ["--config", config, "--run-dir", run_dir]
        cmd += shlex.split(a.extra)
        say("[%d/%d] start %s seed %d: %s" % (i, len(queue), algo, seed, " ".join(cmd[1:])))
        t0 = time.time()
        code = subprocess.call(cmd, cwd=HERE)
        say("[%d/%d] %s seed %d exit %d after %.2f h" % (i, len(queue), algo, seed, code, (time.time() - t0) / 3600))
        if code != 0:
            say("queue stopped (exit %d). Fix the problem and re-run the same command." % code)
            return code
    say("queue finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
