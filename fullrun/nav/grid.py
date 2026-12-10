"""Collision grid semantics (from the game: LevelMap.setCell values, see the mod's "colTypes").

    Empty 0x0, Plain 0x3, OneWay 0xb, Ladder 0x10, RollZone 0x41, Invisible 0x23,
    SlopeRight 0x200, SlopeLeft 0x600.
Seen in PrisonStart besides those: 0x1 / 0x21 (doors: a 1-wide column of them), 0x83 (breakable
ground / wall: Plain + 0x80), 0x12f (carnivorous-plant platforms: one-way).

So bit 0x1 = blocks movement, 0x8 = one-way (blocks only from above), 0x2 = wall, 0x10 = ladder.
Coordinates: grid[cy, cx], cy grows downwards; an entity at cy stands on the cell cy + 1.
"""
import numpy as np

BLOCK, WALL, ONEWAY, LADDER, ROLL = 0x1, 0x2, 0x8, 0x10, 0x40


def classify(coll):
    """Boolean layers of a collision grid (hei, wid)."""
    c = np.asarray(coll)
    oneway = (c & ONEWAY) != 0
    solid = ((c & BLOCK) != 0) & ~oneway          # walls, invisible walls, doors, breakables
    door = solid & ((c & WALL) == 0) & ((c & ROLL) == 0)
    return dict(
        solid=solid,
        oneway=oneway,
        ladder=(c & LADDER) != 0,
        door=door,
        roll=solid & ((c & ROLL) != 0),           # RollZone: a wall the hero gets through by rolling
        floor=solid | oneway,                     # something to stand on
    )


def open_runs(layers, min_len=20, headroom=8):
    """Flat floors with open space above: (cy, cx0, cx1) where the hero can stand on cy for every
    cx0..cx1 and the `headroom` cells above are free. For movement measurements."""
    solid, floor = layers["solid"], layers["floor"]
    hei, wid = solid.shape
    out = []
    for cy in range(headroom, hei - 1):
        ok = floor[cy + 1] & ~solid[cy - headroom + 1:cy + 1].any(axis=0) & ~floor[cy]
        x = 0
        while x < wid:
            if ok[x]:
                x0 = x
                while x < wid and ok[x]:
                    x += 1
                if x - x0 >= min_len:
                    out.append((cy, x0, x - 1))
            x += 1
    return out
