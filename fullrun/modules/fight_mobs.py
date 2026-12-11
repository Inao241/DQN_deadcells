"""FightMobs option (L1), rule version: clear the mobs near the hero, closed loop.

    res = fight_mobs(b, radius=10)

Every 2 frames, from the mod's "mobs" reply (mobs with the attack each is charging, and grenades /
bullets near the hero), the first rule that applies:
1. dodge: an attack that reaches us releases within DODGE_AT frames -> roll toward (under) the mob;
   a grenade within GRENADE_R cells -> roll away from it;
2. a Shield mob facing us (it blocks every frontal hit) -> roll through it, then hit its back;
3. the nearest mob at about our height: walk to it (not while it winds up an attack out of our
   reach: walking into a Zombie's leap was the main way to die), and in reach tap the weapon key;
   within SKILL_RANGE, facing it, fire a skill (slot 0 / 1, whichever is equipped and was not fired
   for SKILL_PERIOD frames: a press while it cools down does nothing).
Ends when no mob is left within radius (success), when the hero dies (dead), when life drops below
flee_below (flee), when no mob at our height is left for a while (unreachable) or at max_frames
(timeout). Result like navigate's: {"status", "frames", "hp_lost", "kills", "left", "reason", "log"}.

All constants measured in the game on PrisonStart at 1 boss cell, StartSword + StartShield
(2026-12-09; README, M2).
"""
from bridge import ATTACK, LEFT, RIGHT, ROLL, SKILL1, SKILL2
from nav.controller import Hero

DIRKEY = {-1: LEFT, 1: RIGHT}
REACH = 1.6                  # cells, hero centre to mob centre, the sword hits at (hit at 1.05)
SAME_LEVEL = 2.5             # |dy| in cells: a mob we can walk to and hit
ATTACK_PERIOD = 12           # tap the weapon key (2 frames) every 12 frames: a held key swings
                             # once; combo 27 / 31 / 36, a Zombie (191 life) dies in ~66 frames
# Attacks to dodge: (mob, skill id) -> cells from which it reaches us. The skill's chargeF counts
# down to the release. Measured on one mob alone (clearmobs keep), damage within 60 frames:
# rolling TOWARD the mob (under / through it) with 5-13 frames of wind-up left took 0 from all four;
# rolling away failed against the leap and the charge (they follow), the shield key took 58.
# Thrown attacks are not here: grenades are dodged by position, kunai do 1-4.
ATTACKS = {
    ("Zombie", "cc"): 2.2,         # swipe 24-29, wind-up 48, hit 2 frames after release
    ("Zombie", "jump"): 9.0,       # leap onto us 36-76, wind-up 57; backing off does not escape it
    ("Shield", "dash"): 8.0,       # charge 22-46, wind-up 48, hit ~8 frames after
    ("Rat", "nibble"): 6.0,        # leap 12-17, wind-up 30, hit ~10 frames after
}
DEFAULT_REACH = 3.0          # cells, for attacks not measured above (Promenade / Ramparts mobs):
                             # rolling under a mob is safe from every melee attack measured so far
DODGE_AT = 12                # roll when the wind-up has this many frames left
GRENADE_R = 3.5              # cells: roll away from a grenade this close (it explodes ~90 frames
                             # after the throw, 37 damage)
FRONT_BLOCKERS = ("Shield",)
ROLL_CD = 28                 # frames between two rolls (a roll lasts ~22)
ROLL_HOLD = 20               # frames after a roll press with only its direction held: an attack or
                             # turn pressed meanwhile cuts the roll short (moved 0-0.5 cells, not 2.2)
SKILL_RANGE = 4.0            # cells: fire skills at a mob this close (grenades, turrets, traps land near)
SKILL_PERIOD = 90            # frames between two presses of the same skill key
UNREACHABLE_AFTER = 20       # frames with no mob at our height before giving up


def _id(m):
    return m.get("uid", m["i"])          # entity indices shift when one is removed


def _left(m):
    a = m.get("atk")
    return None if not a or a.get("f") is None else a["f"]


LEAP_FLIGHT = 20             # frames after a leap's wind-up ends while it is still in the air


def _winding(m, frames, last_atk, dist):
    """True while m winds up (or is still carrying out) an attack and we are more than 0.8 cells
    outside its reach: then we do not walk in. Inside its reach we close in instead (our hits
    interrupt it). A Zombie leap: always (it reaches far; we stand and roll under it)."""
    a = m.get("atk")
    if a:
        if (m["cls"], a["id"]) == ("Zombie", "jump"):
            return True                  # a leap reaches far: stand, the dodge rolls under it
        reach = ATTACKS.get((m["cls"], a["id"]))
        return reach is not None and dist > reach + 0.8
    last = last_atk.get(_id(m))
    return (last is not None and last[0] == "jump" and m["cls"] == "Zombie"
            and frames - last[1] <= LEAP_FLIGHT)


def fight_mobs(b, radius=10, max_frames=1800, flee_below=0.0, verbose=False, trace=None):
    """trace: a list to append (frame, hero x, keys, [(mob, x, attack)]) to every step (debugging)."""
    b.call(cmd="fullstate", on=True)
    s0 = b.call(cmd="state")
    deaths0 = s0["deaths"]               # a lethal hit leaves him at 1 HP and counts a death (mod hook)
    h = Hero(s0["hero"])
    life0, maxlife = h.life, max(1, h.h["maxLife"])
    frames, last_roll, press, dead, away, roll_d = 0, -ROLL_CD, 0, False, 0, 1
    seen, log = set(), []
    last_atk = {}                        # uid -> (skill id, frame its wind-up was last seen)
    skills = [k for k, sk in zip((SKILL1, SKILL2), b.call(cmd="inventory").get("skills") or []) if sk]
    last_skill = {k: -SKILL_PERIOD for k in skills}

    def result(status, reason=""):
        r = b.call(cmd="mobs", r=radius)
        hh = Hero(b.call(cmd="state")["hero"])
        left = [_id(m) for m in r["mobs"]]
        far = {_id(m) for m in b.call(cmd="mobs", r=radius * 3)["mobs"]}
        return dict(status=status, frames=frames, hp_lost=round(max(0, life0 - hh.life) / maxlife, 3),
                    kills=len(seen - far), left=left, reason=reason, end=[hh.cx, hh.cy], log=log)

    def note(**ev):
        log.append(dict(f=frames, **ev))
        if verbose:
            print("    ", log[-1])

    while True:
        r = b.call(cmd="mobs", r=radius)
        mobs, shots = r["mobs"], r.get("shots", [])
        seen |= {_id(m) for m in mobs}
        for m in mobs:
            if m.get("atk"):
                last_atk[_id(m)] = (m["atk"]["id"], frames)
        if dead:
            return result("dead")
        close_shot = any(g["cls"].endswith("Grenade") and abs(g["x"] - h.x) <= GRENADE_R and abs(g["y"] - h.y) <= 3
                         for g in shots)
        if not mobs and not close_shot:
            return result("success")
        if h.life / maxlife < flee_below:
            return result("flee", f"life {h.life}/{maxlife}")
        if frames >= max_frames:
            return result("timeout", f"{len(mobs)} mobs left")

        hx, hy = h.x, h.y
        can_roll = frames - last_roll >= ROLL_CD and h.ground
        keys = []
        danger = None                    # ("toward" | "away", x of what to dodge)
        for m in mobs:
            a = m.get("atk")
            reach = a and ATTACKS.get((m["cls"], a["id"]), DEFAULT_REACH)
            if reach and _left(m) is not None and abs(m["y"] - hy) <= SAME_LEVEL and abs(m["x"] - hx) <= reach and _left(m) <= DODGE_AT:
                danger = ("toward", m["x"])
                why = f"{m['cls']} {a['id']} in {_left(m):.0f}"
                break
        if danger is None:
            for g in shots:
                if g["cls"].endswith("Grenade") and abs(g["x"] - hx) <= GRENADE_R and abs(g["y"] - hy) <= 3:
                    danger, why = ("away", g["x"]), f"grenade at {g['x'] - hx:+.1f}"
                    break
        near = sorted((m for m in mobs if abs(m["y"] - hy) <= SAME_LEVEL), key=lambda m: abs(m["x"] - hx))

        if frames - last_roll < ROLL_HOLD:
            keys = [DIRKEY[roll_d]]                          # let the roll run
        elif danger is not None and can_roll:
            how, x = danger
            d = 1 if x >= hx else -1
            if how == "away":
                d = -d
            keys = [DIRKEY[d], ROLL]
            last_roll, roll_d = frames, d
            note(ev="roll", why=why, d=d, x=round(hx, 2), locked=h.locked, ground=h.ground)
        elif near:
            away = 0
            m = near[0]
            d = 1 if m["x"] >= hx else -1
            dist = abs(m["x"] - hx)
            facing_us = m["dir"] == -d
            if m["cls"] in FRONT_BLOCKERS and facing_us and dist <= 3.0:
                if can_roll and not m.get("atk"):
                    keys = [DIRKEY[d], ROLL]                 # through it, to its back
                    last_roll, roll_d = frames, d
                    note(ev="roll", why=f"behind {m['cls']}", d=d)
                else:
                    keys = [DIRKEY[-d]]                      # keep out of its reach meanwhile
            elif dist > REACH and _winding(m, frames, last_atk, dist):
                leap = m["cls"] == "Zombie"
                keys = [DIRKEY[-d]] if dist < 3.5 and not leap else []   # let it come out, then go in
                press = 0
            elif dist > REACH:
                keys = [DIRKEY[d]]
                press = 0
            else:
                if h.h.get("dir") != d:
                    keys = [DIRKEY[d]]                       # turn round first
                if press % ATTACK_PERIOD == 0:
                    keys.append(ATTACK)
                press += 2
            if dist <= SKILL_RANGE and h.h.get("dir") == d and not (keys and keys[-1] == ROLL):
                k = next((k for k in skills if frames - last_skill[k] >= SKILL_PERIOD), None)
                if k is not None:
                    keys = [x for x in keys if x != ATTACK] + [k]
                    last_skill[k] = frames
                    note(ev="skill", key=k, mob=m["cls"], dist=round(dist, 1))
        else:
            away += 2                                        # e.g. still in the air: wait a little
            if away >= UNREACHABLE_AFTER:
                return result("unreachable", f"{len(mobs)} mobs within {radius} cells, none at our height")

        s = b.step(down=keys, frames=2)
        frames += 2
        if trace is not None:
            trace.append((frames, round(s["hero"]["cx"] + s["hero"]["xr"], 2), keys,
                          [(m["cls"][:3], round(m["x"], 2), m["atk"] and (m["atk"]["id"], m["atk"]["f"]))
                           for m in mobs if abs(m["x"] - hx) < 8 and abs(m["y"] - hy) <= SAME_LEVEL]))
        life_before = h.life
        h = Hero(s["hero"])
        dead = s["deaths"] > deaths0 or h.life <= 1      # 1 HP: as good as dead (see README)
        if h.life < life_before:
            close = [(m["cls"], round(m["x"] - h.x, 1), round(m["y"] - h.y, 1),
                      last_atk.get(_id(m), (None,))[0],
                      frames - last_atk[_id(m)][1] if _id(m) in last_atk else None)
                     for m in mobs if abs(m["x"] - h.x) <= 4 and abs(m["y"] - h.y) <= 3]
            note(ev="hit", dmg=life_before - h.life, keys=keys, close=close,
                 shots=[(g["cls"], round(g["x"] - h.x, 1)) for g in shots if abs(g["x"] - h.x) <= 5])
