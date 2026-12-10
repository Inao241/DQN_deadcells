"""Measure the hero's movement on a flat open floor, frame by frame: walking, jumps (by how long
jump is held), double jumps (second press at frame t), falling. Writes fullrun/nav/physics.json,
which jumps.py turns into navigation edges.

    python fullrun/nav/physics.py [--level PrisonStart --seed 1234]

Positions are feet positions in cells: x = cx + xr, y = cy + yr (y grows downwards).
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from bridge import JUMP, LEFT, RIGHT, Bridge, ensure_game, get_map, goto  # noqa: E402
from nav.grid import classify, open_runs  # noqa: E402

OUT = os.path.join(HERE, "physics.json")


def pos(h):
    return round(h["cx"] + h["xr"], 4), round(h["cy"] + h["yr"], 4)


def start(b, cx, cy):
    b.call(cmd="release")
    b.call(cmd="place", cx=cx, cy=cy)
    b.step(frames=20)                       # land and stand still
    h = b.call(cmd="state")["hero"]
    return h


def record(b, schedule, max_frames=120, stop_on_land=True):
    """schedule(frame) -> keys held in that frame. Returns [(x, y, dx, dy, ground)] per frame,
    starting with the state before the first frame."""
    h = b.call(cmd="state")["hero"]
    traj = [pos(h) + (h["dx"], h["dy"], h["ground"])]
    left_ground = False
    for f in range(max_frames):
        h = b.step(down=schedule(f), frames=1)["hero"]
        traj.append(pos(h) + (round(h["dx"], 4), round(h["dy"], 4), round(h["ground"], 3)))
        if h["ground"] > 0.05:
            left_ground = True
        elif stop_on_land and left_ground and f > 2:
            break
    return traj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="PrisonStart")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--port", type=int, default=5555)
    args = ap.parse_args()
    b = Bridge(args.port, timeout=120)
    try:
        ensure_game(b)
        goto(b, args.level, args.seed)
        b.call(cmd="fullstate", on=True)
        L = classify(get_map(b)["coll"])
        runs = sorted(open_runs(L, min_len=30, headroom=10), key=lambda r: r[1] - r[2])
        if not runs:
            raise RuntimeError("no flat open floor of 30 cells with 10 cells of headroom in this level")
        cy, x0, x1 = runs[0]
        sx = x0 + 3
        print(f"floor y {cy}, x {x0}..{x1}; start at x {sx}")
        res = dict(level=args.level, seed=args.seed, floor=[cy, x0, x1])

        start(b, sx, cy)
        res["walk"] = record(b, lambda f: [RIGHT], max_frames=60, stop_on_land=False)

        # single jumps, jump held for k frames, right held throughout (and one standing jump)
        res["jump"] = {}
        for k in (1, 3, 6, 10, 15, 20, 30, 60):
            start(b, sx, cy)
            res["jump"][k] = record(b, lambda f, k=k: [RIGHT] + ([JUMP] if f < k else []))
        start(b, sx, cy)
        res["jump_up"] = record(b, lambda f: [JUMP] if f < 60 else [])

        # double jumps: full first jump, released at frame 20, second press held from frame t
        res["double"] = {}
        for t in (10, 15, 20, 25, 30, 35, 40):
            start(b, sx, cy)
            res["double"][t] = record(b, lambda f, t=t: [RIGHT] + ([JUMP] if f < min(t - 1, 20) or f >= t else []),
                                      max_frames=160)

        # does input direction change mid-air turn the hero around at once? (air control)
        start(b, sx + 10, cy)
        res["air_reverse"] = record(b, lambda f: ([RIGHT] if f < 10 else [LEFT]) + ([JUMP] if f < 60 else []))
        h = b.call(cmd="state")["hero"]
        res["life_end"] = h["life"]
    finally:
        b.close()
    with open(OUT, "w") as f:
        json.dump(res, f)
    w = res["walk"]
    print(f"walk: x {w[0][0]} -> {w[-1][0]} in {len(w) - 1} frames")
    for k, tr in res["jump"].items():
        ys = [p[1] for p in tr]
        print(f"jump held {k:>2}: apex {min(ys) - tr[0][1]:+.2f} cells, {len(tr) - 1} frames, dx {tr[-1][0] - tr[0][0]:+.2f}")
    for t, tr in res["double"].items():
        ys = [p[1] for p in tr]
        print(f"double at {t:>2}: apex {min(ys) - tr[0][1]:+.2f} cells, {len(tr) - 1} frames, dx {tr[-1][0] - tr[0][0]:+.2f}")
    print("->", OUT)


if __name__ == "__main__":
    main()
