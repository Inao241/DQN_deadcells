"""Reset robustness test: repeated boss-room loads, then an idle hero killed by the boss.

    python dcmod/test_resets.py [--resets 6]
"""
import argparse
import time

from goto_boss import goto_boss
from probe_bridge import Bridge


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resets", type=int, default=6)
    args = ap.parse_args()
    b = Bridge()
    for i in range(args.resets):
        s, n, wall = goto_boss(b)
        levels = set()
        for _ in range(15):
            s = b.call(cmd="step", down=[], frames=20)
            levels.add(s["level"])
        ok = levels == {"Bridge"} and s["boss"] is not None
        print(f"reset {i}: boss after {n} frames / {wall:.2f} s wall; 300 frames later levels {sorted(levels)} "
              f"boss HP {s['boss'] and s['boss']['life']} -> {'OK' if ok else 'FAIL'}")

    # idle until the boss kills the hero
    d0 = s["deaths"]
    t = time.perf_counter()
    frames = 0
    while s["deaths"] == d0 and frames < 20000:
        s = b.call(cmd="step", down=[], frames=30)
        frames += 30
    wall = time.perf_counter() - t
    print(f"death after {frames} frames ({frames / 60:.0f} s game time, {wall:.1f} s wall): "
          f"deaths {d0}->{s['deaths']}, hero {s['hero']}, level {s['level']}")
    for _ in range(10):
        s = b.call(cmd="step", down=[], frames=30)
    print(f"300 frames after death: level {s['level']}, hero life {s['hero'] and s['hero']['life']}")
    s, n, wall = goto_boss(b)
    print(f"reset after death: boss after {n} frames / {wall:.2f} s, hero {s['hero']['life']}/{s['hero']['maxLife']}")


if __name__ == "__main__":
    main()
