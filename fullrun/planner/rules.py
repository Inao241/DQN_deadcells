"""Rule planner (L2 baseline): walk to the level's main exit, fight whatever gets in the way.

    res = run_level(b, exit="T_Courtyard")

Loop: navigate to the exit, interrupted as soon as a mob is within ENGAGE cells at about our
height; then fight_mobs until those are dead (or out of reach); then navigate again. Same options
the LLM policy gets through env.py, so this is also its baseline.
"""
from modules.fight_mobs import ATTACKS, GRENADE_R, SAME_LEVEL, fight_mobs
from modules.interact import drink
from modules.navigate import navigate

ENGAGE = 6                   # cells: a mob this close interrupts navigation
FIGHT_RADIUS = 10


def mob_near(b, deaths0, ignore=(), r=ENGAGE, hits=None):
    """stop() for navigate: a reason when the hero died; when a live mob (not in ignore: uids) is
    within r cells at about our height; when any mob winds up an attack that reaches us
    (FightMobs dodges it). hits: a list to log life lost while walking."""
    last = {"life": None}

    def stop(h):
        rr = b.call(cmd="mobs", r=max(r, 10))
        if hits is not None and last["life"] is not None and h.life < last["life"]:
            hits.append(dict(dmg=last["life"] - h.life, x=round(h.x, 1), y=round(h.y, 1),
                             close=[(m["cls"], round(m["x"] - h.x, 1), round(m["y"] - h.y, 1),
                                     m["atk"] and m["atk"]["id"]) for m in rr["mobs"]
                                    if abs(m["x"] - h.x) <= 5 and abs(m["y"] - h.y) <= 4],
                             shots=[g["cls"] for g in rr.get("shots", []) if abs(g["x"] - h.x) <= 5]))
        last["life"] = h.life
        if h.life <= 1 or b.call(cmd="state")["deaths"] > deaths0:
            return "dead"
        for m in rr["mobs"]:
            dx, dy = abs(m["x"] - h.x), abs(m["y"] - h.y)
            a = m.get("atk")
            reach = a and ATTACKS.get((m["cls"], a["id"]))
            if reach and dx <= reach and dy <= SAME_LEVEL:
                return f"{m['cls']} {a['id']} at ({m['x']:.0f}, {m['y']:.0f})"
            if dx <= r and dy <= SAME_LEVEL and m.get("uid", m["i"]) not in ignore:
                return f"{m['cls']} at ({m['x']:.0f}, {m['y']:.0f})"
        for g in rr.get("shots", []):
            # only a grenade about to land on us: stopping for every grenade around made navigation
            # and fighting take turns dozens of times (M2); this close FightMobs rolls away from it
            if g["cls"].endswith("Grenade") and abs(g["x"] - h.x) <= GRENADE_R and abs(g["y"] - h.y) <= 3:
                return f"grenade at {g['x'] - h.x:+.1f}"
        return None
    return stop


DRINK_BELOW = 0.4            # drink from the flask after a fight below this fraction of max life


def run_level(b, exit=None, max_frames=36000, max_options=60, verbose=False, flask=None, target=None,
              fight=fight_mobs):
    """Walk to the level's exit (or to target: a navigate target, e.g. {"uid": u} of an item),
    fighting the mobs in the way with `fight` (the rule FightMobs, or a learned one with the same
    signature and result: modules/fight_mobs_btr.py)."""
    target = target or {"exit": exit}
    frames, options, trace = 0, 0, []
    s0 = b.call(cmd="state")
    life0, deaths0 = s0["hero"]["life"], s0["deaths"]
    def _dead(b):                    # the mod turns a lethal hit into 1 HP + a death count
        s = b.call(cmd="state")
        return s["deaths"] > deaths0 or s["hero"]["life"] <= 1
    nav_fails = 0
    ignore = set()                   # uids of mobs a fight could not reach: walk on past them
    while options < max_options and frames < max_frames:
        options += 1
        nav_hits = []
        r = navigate(b, target, max_frames=min(7200, max_frames - frames),
                     stop=mob_near(b, deaths0, ignore, hits=nav_hits), verbose=verbose == 2)
        frames += r["frames"]
        life_now = b.call(cmd="state")["hero"]["life"]
        trace.append(("navigate", r["status"], r["frames"], r["reason"], r["hp_lost"], life_now, nav_hits))
        if verbose:
            print(f"  navigate: {r['status']} {r['frames']} f {r['reason']}")
        if r["status"] == "success" and not _dead(b):
            return _result("success", frames, options, life0, b, trace)
        if _dead(b):
            return _result("dead", frames, options, life0, b, trace)
        if r["status"] != "interrupted":
            nav_fails = nav_fails + 1 if r["status"] == "fail" else 0
            if nav_fails >= 3:
                return _result("fail", frames, options, life0, b, trace, r["reason"])
            continue
        nav_fails = 0
        options += 1
        f = fight(b, radius=FIGHT_RADIUS, max_frames=min(1800, max_frames - frames), verbose=verbose)
        frames += f["frames"]
        trace.append(("fight", f["status"], f["frames"], f.get("reason", ""), f["log"]))
        if verbose:
            print(f"  fight: {f['status']} {f['frames']} f, kills {f['kills']}, hp lost {f['hp_lost']:.0%} {f.get('reason', '')}")
        if f["status"] == "dead" or _dead(b):
            return _result("dead", frames, options, life0, b, trace)
        h = b.call(cmd="state")["hero"]
        if flask is not None and flask.charges > 0 and h["life"] < DRINK_BELOW * h["maxLife"]:
            d = drink(b, flask)
            frames += d["frames"]
            trace.append(("drink", d["status"], d["frames"], d["healed"], flask.charges))
            if verbose:
                print(f"  drink: +{d['healed']}, {flask.charges} charge(s) left")
        if f["status"] in ("unreachable", "timeout"):
            # walk on past them: every mob around, not only the fight's leftovers (one behind a wall
            # kept stopping navigation and the fight kept finding it out of reach: 30 rounds)
            ignore |= set(f["left"]) | {m.get("uid", m["i"]) for m in b.call(cmd="mobs", r=ENGAGE + 6)["mobs"]}
    return _result("timeout", frames, options, life0, b, trace)


def _result(status, frames, options, life0, b, trace, reason=""):
    h = b.call(cmd="state")["hero"]
    life = h["life"] if h else 0
    maxlife = h["maxLife"] if h else 1
    return dict(status=status, frames=frames, options=options, hp_lost=round(max(0, life0 - life) / maxlife, 3),
                life=life, reason=reason, trace=trace)
