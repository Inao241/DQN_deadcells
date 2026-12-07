"""After a reset, hold right and log hero/boss positions: when does the boss engage?

    python dcmod/probe_walkin.py [--chunks 40] [--shot-at 20 --shot out.png]
"""
import argparse

from goto_boss import goto_boss
from probe_bridge import Bridge

RIGHT = 39


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=int, default=40)
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--shot-at", type=int, default=-1)
    ap.add_argument("--shot")
    args = ap.parse_args()
    b = Bridge()
    goto_boss(b)
    prev = None
    for i in range(args.chunks):
        s = b.call(cmd="step", down=[RIGHT], frames=args.frames)
        h, bo = s["hero"], s["boss"]
        bk = (bo["cx"], round(bo["xr"], 2)) if bo else None
        moved = "<- boss moved" if prev is not None and bk != prev else ""
        print(f"{(i + 1) * args.frames:4d}f hero cx {h['cx']:3d} life {h['life']:5d} | "
              f"boss {bo and bo['cx']} xr {bo and round(bo['xr'], 2)} life {bo and bo['life']} {moved}")
        prev = bk
        if i == args.shot_at and args.shot:
            from drive import shot
            shot(args.shot)


if __name__ == "__main__":
    main()
