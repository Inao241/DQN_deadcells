"""Dump a level's map from the RLBridge mod: .npz + .json + a PNG to check against the game.

    python fullrun/mapdump.py                          # the level the hero is in
    python fullrun/mapdump.py --level Bridge --seed 1  # load a level first (training mode)
    python fullrun/mapdump.py --levels                 # list the game's levels

Output: fullrun/out/map_<level>_<seed>.{npz,json,png}. The PNG colours each distinct collision value
(the meaning of the bits is not known yet: compare with the game), outlines rooms, draws platforms
(white lines at walkY) and marks the hero (cyan), mobs (red), elites (magenta) and exits (green).
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bridge import Bridge, ensure_game, get_map, goto  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")


def draw(m, ents, hero, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle

    coll = m["coll"]
    vals = sorted(np.unique(coll).tolist())
    cmap = plt.get_cmap("tab20")
    rgb = np.zeros(coll.shape + (3,))
    handles = []
    for k, v in enumerate(vals):
        c = (0.05, 0.05, 0.08) if v == 0 else cmap(k % 20)[:3]
        rgb[coll == v] = c
        handles.append(Patch(color=c, label=f"{v} (0x{v:x}): {int((coll == v).sum())}"))
    h, w = coll.shape
    fig, ax = plt.subplots(figsize=(max(8, w / 12), max(5, h / 12)), dpi=100)
    ax.imshow(rgb, origin="upper", interpolation="nearest")
    for r in m["rooms"]:
        ax.add_patch(Rectangle((r["x"] - .5, r["y"] - .5), r["wid"], r["hei"], fill=False, ec="yellow", lw=.6, alpha=.6))
        ax.text(r["x"], r["y"] + 1, f'{r["id"]} {r["type"] or ""}', color="yellow", fontsize=5, va="top")
    for p in m["platforms"]:
        ax.plot([p["left"] - .5, p["left"] + p["wid"] - .5], [p["walkY"] + .5] * 2, color="white", lw=.8)
    for e in ents:
        x, y = e["cx"] + e["xr"], e["cy"] + e["yr"]
        if e.get("dest"):
            ax.plot(x, y, "s", color="lime", ms=6)
            ax.text(x, y - 1.5, e["dest"] + (" (locked)" if e.get("locked") else ""), color="lime", fontsize=6)
        elif e["mob"] and e["alive"]:
            ax.plot(x, y, "o", color="magenta" if e["elite"] else "red", ms=3)
    if hero:
        ax.plot(hero["cx"] + hero["xr"], hero["cy"] + hero["yr"], "*", color="cyan", ms=10)
    ax.set_title(f'{m["level"]}  {w}x{h}  map seed {m["seed"]}  game seed {m["gameSeed"]}')
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=7, title="collision value")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def dump(b, tag=None):
    m = get_map(b)
    ents = b.call(cmd="entities")["entities"]
    hero = b.call(cmd="state")["hero"]
    tag = tag or f'{m["level"]}_{m["gameSeed"]}'
    os.makedirs(OUT, exist_ok=True)
    base = os.path.join(OUT, "map_" + tag)
    np.savez_compressed(base + ".npz", coll=m["coll"], room=m["room"])
    meta = {k: v for k, v in m.items() if k not in ("coll", "room")}
    meta["entities"] = ents
    meta["hero"] = hero
    with open(base + ".json", "w") as f:
        json.dump(meta, f, indent=1)
    draw(m, ents, hero, base + ".png")
    vals = Counter(m["coll"].ravel().tolist())
    print(f'{m["level"]}: {m["wid"]}x{m["hei"]} (collisions array {m["ncoll"]} ints), map seed {m["seed"]}, '
          f'game seed {m["gameSeed"]}, {len(m["rooms"])} rooms, {len(m["platforms"])} platforms')
    print("  collision values:", ", ".join(f"{v} (0x{v:x}) x{n}" for v, n in sorted(vals.items())))
    print("  next levels:", m["next"])
    exits = [e for e in ents if e.get("dest")]
    print("  exits:", [(e["cls"], e["dest"], e["cx"], e["cy"], e["locked"]) for e in exits])
    print("  entities:", Counter(e["cls"] for e in ents).most_common(12))
    print("  hero:", hero)
    print("  ->", base + ".png")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", help="load this level first (goto, in the current game)")
    ap.add_argument("--seed", type=int, help="run seed for --level (default: the game's own)")
    ap.add_argument("--levels", action="store_true", help="list the game's levels and exit")
    ap.add_argument("--port", type=int, default=5555)
    args = ap.parse_args()
    b = Bridge(args.port)
    try:
        if args.levels:
            r = b.call(cmd="levels")
            if r["uncast"]:
                print("rows that are not level rows:", r["uncast"])
            for lv in r["levels"]:
                print(f'{lv["id"]:<24} depth {lv["mapDepth"]:>3} world {lv["worldDepth"]:>3}  {lv["name"]!s:<30} '
                      f'-> {[(n["level"], n["gates"]) for n in lv["next"]]}')
            os.makedirs(OUT, exist_ok=True)
            with open(os.path.join(OUT, "levels.json"), "w") as f:
                json.dump(r, f, indent=1)
            return
        ensure_game(b)
        if args.level:
            s, n = goto(b, args.level, args.seed)
            print(f"in {s['level']} after {n} frames")
        dump(b)
    finally:
        b.close()


if __name__ == "__main__":
    main()
