"""Interact option (L1): use an exit, for now (items, shops and scrolls come later).

    res = use_exit(b, "PrisonCourtyard")     # the hero must be at that exit (navigate there first)

The exit door is activated through the mod ("interact" with "force": in training mode the game's
canBeActivated refuses every exit, but onActivate still runs the real level transition: the next
level is generated with the forced seed, the hero keeps his life and gear and appears at its
entrance). Then frames run until the new level is loaded and the hero can move.

Result: {"status": "success" | "fail", "frames", "level", "reason"}.
"""

LOAD_MAX_FRAMES = 3000     # PrisonStart -> T_Courtyard took 440 frames (2026-12-10)
LOAD_CHUNK = 10


def exit_entity(b, dest):
    ents = b.call(cmd="entities")["entities"]
    return next((e for e in ents if e.get("dest") == dest), None)


def use_exit(b, dest, max_frames=LOAD_MAX_FRAMES):
    s = b.call(cmd="state")
    here = s["level"]
    e = exit_entity(b, dest)
    if e is None:
        return dict(status="fail", frames=0, level=here, reason=f"no exit to {dest} in {here}")
    b.call(cmd="release")
    r = b.call(cmd="interact", i=e["i"], force=True)
    if not r["done"]:
        return dict(status="fail", frames=0, level=here,
                    reason=f"exit {e['i']} not activated (distance {r['dist']:.1f} cells, needs <= 3)")
    n = 0
    while n < max_frames:
        s = b.step(frames=LOAD_CHUNK)
        n += LOAD_CHUNK
        h = s["hero"]
        if s["level"] == dest and h is not None and not h["locked"] and s["cine"] is None:
            return dict(status="success", frames=n, level=dest, reason="")
    return dict(status="fail", frames=n, level=s["level"], reason=f"{dest} not loaded after {n} frames")


# ---------------------------------------------------------------- health flask
# Training mode has no health flask, so the planner models one (assumed values, not measured: a
# real run cannot be started here; README, M3): FLASK_CHARGES charges, each heals FLASK_HEAL of max
# life, all refilled in every passage level (the run's flask refills there). Drinking: the hero
# stands still DRINK_FRAMES, then the mod heals him.
FLASK_CHARGES = 2
FLASK_HEAL = 0.5
DRINK_FRAMES = 30


class Flask:
    def __init__(self, charges=FLASK_CHARGES, heal=FLASK_HEAL):
        self.max_charges = self.charges = charges
        self.heal = heal

    def refill(self):
        self.charges = self.max_charges


def drink(b, flask):
    """One charge: {"status": "success" | "fail", "frames", "healed"}."""
    if flask is None or flask.charges <= 0:
        return dict(status="fail", frames=0, healed=0, reason="flask empty")
    b.call(cmd="release")
    s = b.step(frames=DRINK_FRAMES)
    h = s["hero"]
    flask.charges -= 1
    s = b.call(cmd="heal", v=int(round(flask.heal * h["maxLife"])))
    return dict(status="success", frames=DRINK_FRAMES, healed=s["hero"]["life"] - h["life"], reason="")
