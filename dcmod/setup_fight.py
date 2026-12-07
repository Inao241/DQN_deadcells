"""From the main menu to the training dojo with the paper's loadout, via the RLBridge mod.

    python dcmod/setup_fight.py [--shot out.png]
"""
import argparse
import json

from probe_bridge import Bridge

LOADOUT = dict(items=["NunchuckPan", "WarriorShield", "P_DmgKill"],
               brutality=15, tactics=7, survival=7, level=None)


def brief(inv):
    """Inventory without the long item list: equipped items only."""
    inv = dict(inv)
    inv["equipped"] = [i["kind"] for i in inv.pop("items", []) if i["equipped"]]
    return inv


def run_until(b, cond, chunk=30, max_frames=6000, what=""):
    s = b.call(cmd="state")
    n = 0
    while not cond(s):
        if n >= max_frames:
            raise TimeoutError(f"{what}: not reached after {n} frames, state {s}")
        s = b.call(cmd="step", down=[], frames=chunk)
        n += chunk
    return s, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shot")
    args = ap.parse_args()
    b = Bridge()
    s = b.call(cmd="state")
    if s["hero"] is None:
        # wait for the main menu to be up (game start), then launch training mode
        b.call(cmd="step", down=[], frames=300)
        b.call(cmd="train")
        s, n = run_until(b, lambda s: s["hero"] is not None and s["level"], what="training game")
        print(f"in level {s['level']} after {n} frames")
        # the level transition still runs for a while and re-inits the hero: let it finish
        b.call(cmd="step", down=[], frames=600)
    inv = b.call(cmd="inventory")
    print("before:", json.dumps(brief(inv)))
    r = b.call(cmd="loadout", **LOADOUT)
    print("loadout: failed", r["failed"], json.dumps(brief(r["inventory"])))
    b.call(cmd="step", down=[], frames=120)
    print("after 120 frames:", json.dumps(brief(b.call(cmd="inventory"))))
    print("doors:", json.dumps(b.call(cmd="doors")))
    ents = b.call(cmd="entities")
    from collections import Counter
    print("entities:", ents["level"], Counter(e["cls"] for e in ents["entities"]).most_common())
    if args.shot:
        from drive import shot
        shot(args.shot)


if __name__ == "__main__":
    main()
