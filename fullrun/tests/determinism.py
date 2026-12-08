"""Determinism tests for TAS-style replay (fullrun/README.md, section 4). Needs the modded game running.

    python fullrun/tests/determinism.py --level <id> [--seed 1234] [--steps 300] [--reps 2]

A. Level generation: the same run seed gives the same level (collision grid digest, map seed, entity
   count and layout hash), and another seed gives a different one. Also shows whether the game's
   own seed (none forced) changes between loads.
B. Input replay: load the level with the same seed, play the same pseudo-random key sequence
   (`--steps` x 12 frames), hash hero + entities after every step; compare the runs step by step.

Runs in the current game (training mode if a game has to be started: no run save is touched).
Writes fullrun/out/determinism_<level>.json.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from bridge import ATTACK, JUMP, LEFT, RIGHT, ROLL, DOWN, Bridge, ensure_game, get_map, goto, grid_digest  # noqa: E402

OUT = os.path.join(os.path.dirname(HERE), "out")
STEP_FRAMES = 12
# key sets the replay picks from: idle, walk, jump, drop, roll, attack
KEYSETS = [[], [LEFT], [RIGHT], [RIGHT], [LEFT, JUMP], [RIGHT, JUMP], [JUMP], [DOWN, JUMP], [RIGHT, ROLL], [LEFT, ROLL], [ATTACK]]


def load(b, level, seed):
    goto(b, level, seed)
    m = get_map(b)
    h = b.call(cmd="hash")
    return dict(grid=grid_digest(m), map_seed=m["seed"], game_seed=m["gameSeed"], wid=m["wid"], hei=m["hei"],
                rooms=len(m["rooms"]), n=h["n"], hash=h["hash"])


def test_levelgen(b, level, seed, reps):
    print(f"== A. level generation: {level}")
    runs = {"seed": [], "other": [], "none": []}
    for _ in range(reps):
        runs["seed"].append(load(b, level, seed))
    runs["other"].append(load(b, level, seed + 1))
    for _ in range(2):
        runs["none"].append(load(b, level, None))
    for k, rs in runs.items():
        for r in rs:
            print(f"  {k:<5} grid {r['grid']} map seed {r['map_seed']:>11} game seed {r['game_seed']!s:>11} "
                  f"{r['wid']}x{r['hei']} rooms {r['rooms']:>3} entities {r['n']:>4} hash {r['hash']}")
    same = all(r["grid"] == runs["seed"][0]["grid"] and r["map_seed"] == runs["seed"][0]["map_seed"]
               for r in runs["seed"])
    same_ents = all(r["hash"] == runs["seed"][0]["hash"] for r in runs["seed"])
    differs = runs["other"][0]["grid"] != runs["seed"][0]["grid"]
    print(f"  same seed -> same grid: {same}; same entity layout at entry: {same_ents}; "
          f"seed+1 -> different grid: {differs}")
    return dict(runs=runs, same_grid=same, same_entities=same_ents, other_differs=differs)


def place_near_mob(b):
    """Put the hero on the cell of the living mob nearest to him, so the replay has a fight in it."""
    h = b.call(cmd="state")["hero"]
    mobs = [e for e in b.call(cmd="entities")["entities"] if e["mob"] and e["alive"]]
    m = min(mobs, key=lambda e: abs(e["cx"] - h["cx"]) + abs(e["cy"] - h["cy"]))
    b.call(cmd="place", cx=m["cx"], cy=m["cy"])
    return m


def replay(b, level, seed, seq, near_mob=False, clock=False):
    goto(b, level, seed, clock=clock)
    if near_mob:
        m = place_near_mob(b)
        print(f"    hero put on {m['cls']} at ({m['cx']}, {m['cy']})")
    hashes = [b.call(cmd="hash")]
    for keys in seq:
        b.step(down=keys, frames=STEP_FRAMES)
        hashes.append(b.call(cmd="hash"))
    b.call(cmd="release")
    return hashes


def test_replay(b, level, seed, steps, reps, near_mob=False, clock=False):
    print(f"== B. input replay: {level}, seed {seed}, {steps} steps x {STEP_FRAMES} frames"
          + (", starting on a mob" if near_mob else "") + (", lockstep clock" if clock else ", real wall clock"))
    rng = np.random.default_rng(0)
    seq = [KEYSETS[i] for i in rng.integers(len(KEYSETS), size=steps)]
    runs = []
    for k in range(reps):
        t = time.perf_counter()
        runs.append(replay(b, level, seed, seq, near_mob, clock))
        last = runs[-1][-1]
        st = b.call(cmd="state")["hero"]
        print(f"  run {k}: {time.perf_counter() - t:.1f} s, last hash {last['hash']} hero {last['hero']} "
              f"level {last['level']} entities {last['n']}, hero HP {st['life']}/{st['maxLife']}")
    steady = [i for i in range(steps + 1) if len({r[i]["hash"] for r in runs}) > 1]
    print(f"  steps whose full hash differs: {len(steady)} of {steps + 1}"
          + (f" (entity counts there: {sorted({r[i]['n'] for r in runs for i in steady})})" if steady else ""))
    first_div = None
    for i in range(steps + 1):
        if len({r[i]["hash"] for r in runs}) > 1:
            first_div = i
            break
    if first_div is None:
        print(f"  identical over all {steps} steps")
    else:
        hero_div = next((i for i in range(steps + 1) if len({r[i]["hero"] for r in runs}) > 1), None)
        print(f"  first difference after step {first_div} (frame {first_div * STEP_FRAMES} after the load); "
              f"hero part first differs after step {hero_div}")
        for k, r in enumerate(runs):
            print(f"    run {k} at step {first_div}: {r[first_div]}")
    return dict(first_divergence=first_div, steps=steps, hashes=[[h["hash"] for h in r] for r in runs],
                hero=[[h["hero"] for h in r] for r in runs], n=[[h["n"] for h in r] for r in runs])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", required=True, help="level id (python fullrun/mapdump.py --levels)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--near-mob", action="store_true", help="start the replay on the nearest mob")
    ap.add_argument("--skip-levelgen", action="store_true")
    ap.add_argument("--clock", action="store_true",
                    help="lockstep wall clock in the replay (needed for identical replays)")
    ap.add_argument("--bc", type=int, default=1, help="active boss cells (difficulty)")
    ap.add_argument("--vsync", action="store_true", help="leave vsync on (level loads ~10x slower)")
    ap.add_argument("--port", type=int, default=5555)
    args = ap.parse_args()
    b = Bridge(args.port, timeout=120)
    try:
        ensure_game(b, bc=args.bc, vsync=args.vsync)
        res = dict(level=args.level, seed=args.seed, near_mob=args.near_mob, clock=args.clock)
        if not args.skip_levelgen:
            res["levelgen"] = test_levelgen(b, args.level, args.seed, args.reps)
        res["replay"] = test_replay(b, args.level, args.seed, args.steps, args.reps, args.near_mob, args.clock)
    finally:
        b.close()
    os.makedirs(OUT, exist_ok=True)
    tag = ("_mob" if args.near_mob else "") + ("_clock" if args.clock else "")
    path = os.path.join(OUT, f"determinism_{args.level}{tag}.json")
    with open(path, "w") as f:
        json.dump(res, f)
    print("->", path)


if __name__ == "__main__":
    main()
