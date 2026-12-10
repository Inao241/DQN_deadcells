"""FightMobs against one mob at a time: tune the rules per mob kind.

    python fullrun/tests/duel.py [--kinds Zombie,Shield,Rat,Grenader,KunaiMaster] [--seeds 1234,1,2]
                                 [--per-seed 2] [--dist 6] [--verbose]

For each seed and kind: up to per-seed mobs of that kind standing on a floor; every other mob of the
level removed (clearmobs keep), the hero put `dist` cells from it on the same floor, then
fight_mobs. Prints life lost and the outcome per duel and a summary per kind.
"""
import argparse
import collections
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from bridge import Bridge, ensure_game, get_map, goto  # noqa: E402
from modules.fight_mobs import fight_mobs  # noqa: E402
from nav.grid import classify  # noqa: E402

LOADOUT = ["StartSword", "StartShield"]


def spot(layers, mx, my, dist):
    """A cell `dist` cells left or right of the mob on the same floor, or None."""
    cy = int(round(my)) - 1
    solid, floor = layers["solid"], layers["floor"]
    for d in (-1, 1):
        cx = int(mx) + d * dist
        ok = all(floor[cy + 1, x] and not solid[cy - 2:cy + 1, x].any()
                 for x in range(min(cx, int(mx)), max(cx, int(mx)) + 1))
        if ok:
            return cx, cy
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", default="Zombie,Shield,Rat,Grenader,KunaiMaster")
    ap.add_argument("--seeds", default="1234,1,2")
    ap.add_argument("--per-seed", type=int, default=2)
    ap.add_argument("--dist", type=int, default=6)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    b = Bridge(timeout=120)
    stats = collections.defaultdict(list)
    try:
        ensure_game(b)
        b.call(cmd="fullstate", on=True)
        for seed in map(int, args.seeds.split(",")):
            goto(b, "PrisonStart", seed)
            layers = classify(get_map(b)["coll"])
            mobs = [m for m in b.call(cmd="mobs", r=999)["mobs"] if abs(m["y"] - round(m["y"])) < 0.01]
            for kind in args.kinds.split(","):
                n = 0
                for m in (m for m in mobs if m["cls"] == kind):
                    if n >= args.per_seed:
                        break
                    at = spot(layers, m["x"], m["y"], args.dist)
                    if at is None:
                        continue
                    n += 1
                    goto(b, "PrisonStart", seed)        # a reload: new uids, find the mob again
                    b.call(cmd="loadout", items=LOADOUT)
                    again = min((x for x in b.call(cmd="mobs", r=999)["mobs"] if x["cls"] == kind),
                                key=lambda x: abs(x["x"] - m["x"]) + abs(x["y"] - m["y"]))
                    b.call(cmd="clearmobs", keep=[again["uid"]])
                    b.call(cmd="place", cx=at[0], cy=at[1])
                    b.step(frames=2)
                    r = fight_mobs(b, radius=14, max_frames=1500, verbose=args.verbose)
                    stats[kind].append(r)
                    print(f"seed {seed:>5} {kind:<12} {r['status']:<11} {r['frames']:>5} f  life lost {r['hp_lost']:>4.0%}"
                          f"  rolls {sum(1 for e in r['log'] if e['ev'] == 'roll'):>2}"
                          f"  hits {[e['dmg'] for e in r['log'] if e['ev'] == 'hit']}", flush=True)
    finally:
        b.close()
    print()
    for kind, rs in stats.items():
        won = sum(r["status"] == "success" for r in rs)
        print(f"{kind:<12} {won}/{len(rs)} won, mean life lost {sum(r['hp_lost'] for r in rs) / len(rs):.0%}, "
              f"mean frames {sum(r['frames'] for r in rs) / len(rs):.0f}")


if __name__ == "__main__":
    main()
