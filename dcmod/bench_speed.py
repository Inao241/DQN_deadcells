"""Throughput of the lockstep env in a live boss fight, vs. real time (60 game frames/s = 1x).

Random keys, 12 game frames per agent step (the old decision interval). Mode "1 render" = one
bridge call per step (frames 1-11 logic only, frame 12 rendered); "4 renders" = 4 bridge calls per
step (8+1+1+1+1 frames, the last 4 rendered), what a 4-frame observation needs.

    python dcmod/bench_speed.py [--steps 300]
"""
import argparse
import random
import time

from goto_boss import goto_boss
from probe_bridge import Bridge

KEYS = [37, 39, 38, 32, 160, 16, 49, 50]  # left right up space lshift shift 1 2


def fight_start(b):
    goto_boss(b)
    b.call(cmd="step", down=[39], frames=400)   # walk in, the boss engages
    b.call(cmd="step", down=[], frames=200)


def run(b, steps, renders):
    deaths0 = b.call(cmd="state")["deaths"]
    t = time.perf_counter()
    frames = 0
    for _ in range(steps):
        down = random.sample(KEYS, random.randint(0, 2))
        if renders == 1:
            s = b.call(cmd="step", down=down, frames=12)
        else:
            s = b.call(cmd="step", down=down, frames=12 - (renders - 1))
            for _ in range(renders - 1):
                s = b.call(cmd="step", down=down, frames=1)
        frames += 12
        if s["deaths"] != deaths0 or not s["boss"] or s["boss"]["life"] <= 0:
            fight_start(b)
            deaths0 = b.call(cmd="state")["deaths"]
    wall = time.perf_counter() - t
    return wall, frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    random.seed(0)
    ap.add_argument("--vsync", type=int, default=0)
    args = ap.parse_args()
    b = Bridge()
    print(b.call(cmd="vsync", on=bool(args.vsync)))
    fight_start(b)
    for renders in (1, 4):
        wall, frames = run(b, args.steps, renders)
        fps = frames / wall
        print(f"{renders} render(s)/step: {args.steps} steps in {wall:.2f} s -> "
              f"{1000 * wall / args.steps:.1f} ms/step, {args.steps / wall:.0f} steps/s, "
              f"{fps:.0f} game fps = {fps / 60:.0f}x real time")
    b.call(cmd="release")


if __name__ == "__main__":
    main()
