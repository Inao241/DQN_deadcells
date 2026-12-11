"""Rule planner over a whole route: level after level to the Concierge (M3).

    res = run_route(b, seed=1)

Each mob level: run_level (navigate + fight_mobs, planner/rules.py) to the route's exit.
Each passage level (T_*, no mobs): navigate to its exit. Then Interact.use_exit takes the exit: a
real level transition, life and gear carried over. In the boss level: fight_boss (the DQN).

With an llm (llm.LocalLLM), the build is chosen as in a real run (planner/loot.py): at the start
of each mob level the LLM picks which items to fetch (weapons / skills into a slot, scrolls with a
stat), which are then walked to and taken; in each passage it picks a mutation.

fight: the FightMobs module (default the rule one; e.g. functools.partial(fight_mobs_btr, policy=pol)).

The run starts with goto(PrisonStart) in training mode (README section 3, M3: no NewGame, the
run save may be synced), so the levels are generated with the forced seed: the same seed gives
the same levels.
"""
import time

from bridge import goto
from modules.fight_boss import BOSS_LEVEL, fight_boss
from modules.interact import Flask, drink, use_exit
from modules.navigate import navigate
from planner.loot import choose_mutation, collect, hero_summary
from planner.rules import run_level

# (level, exit taken): PrisonStart -> Promenade -> Ramparts -> Black Bridge
ROUTE = [
    ("PrisonStart", "T_Courtyard"),
    ("T_Courtyard", "PrisonCourtyard"),
    ("PrisonCourtyard", "T_Roof"),
    ("T_Roof", "PrisonRoof"),
    ("PrisonRoof", "T_Bridge"),
    ("T_Bridge", BOSS_LEVEL),
]
START_GEAR = ["StartSword", "StartShield"]
LEVEL_MAX_FRAMES = {"PrisonStart": 36000, "PrisonCourtyard": 72000, "PrisonRoof": 72000}


def is_passage(level):
    return level.startswith("T_")


def run_route(b, seed, route=ROUTE, gear=START_GEAR, boss=True, boss_loadout="training", verbose=False,
              flask=True, llm=None, fight=None):
    """Returns {"status": "success" | "dead" | "fail" | "timeout", "level" (where it ended),
    "levels": [per-level results], "boss": fight_boss result or None, "frames", "wall_s"}."""
    t0 = time.perf_counter()
    goto(b, route[0][0], seed)
    if gear:
        # maxlife: the game's own max life for this gear and these scrolls
        r = b.call(cmd="loadout", items=list(gear), maxlife=True)
        if r["failed"]:
            raise RuntimeError(f"loadout: {r['failed']}")
    levels, frames = [], 0
    fl = Flask() if flask else None

    def done(status, level, boss_res=None):
        return dict(status=status, level=level, levels=levels, boss=boss_res, frames=frames,
                    wall_s=round(time.perf_counter() - t0, 1))

    for level, exit in route:
        s = b.call(cmd="state")
        if s["level"] != level:
            return done("fail", s["level"])
        h = s["hero"]
        tl = time.perf_counter()
        if is_passage(level):
            # the mutation room's door opens once a mutation is picked: the LLM picks one (or,
            # without an LLM, none and the mod opens the door; README, M3)
            mutation = choose_mutation(b, llm) if llm is not None else (b.call(cmd="perkdoor") and None)
            if fl is not None:
                # drink what would not be wasted, then refill (the passage's fountain)
                while fl.charges > 0 and b.call(cmd="state")["hero"]["life"] <= (1 - fl.heal) * h["maxLife"]:
                    frames += drink(b, fl)["frames"]
                fl.refill()
            r = navigate(b, {"exit": exit}, max_frames=12000)
            r = dict(status=r["status"], frames=r["frames"], reason=r["reason"], trace=[], mutation=mutation)
        else:
            loot = None
            if llm is not None:
                loot = collect(b, llm, level, fl, verbose=verbose, fight=fight)
                frames += loot["frames"]
            if loot is not None and loot["status"] == "dead":
                r = dict(status="dead", frames=0, reason="while fetching items", trace=[])
            else:
                r = run_level(b, exit, max_frames=LEVEL_MAX_FRAMES.get(level, 72000), verbose=verbose, flask=fl,
                              **({"fight": fight} if fight else {}))
            r["loot"] = loot
        frames += r["frames"]
        e = dict(level=level, exit=exit, status=r["status"], frames=r["frames"], reason=r.get("reason", ""),
                 life_in=h["life"], max_life=h["maxLife"], life_out=b.call(cmd="state")["hero"]["life"],
                 wall_s=round(time.perf_counter() - tl, 1), trace=r.get("trace", []),
                 flask=fl.charges if fl is not None else None, loot=r.get("loot"), mutation=r.get("mutation"),
                 hero=hero_summary(b))
        levels.append(e)
        if verbose:
            print(f" {level:<16} {e['status']:<8} {e['frames']:>6} f, life {e['life_in']} -> {e['life_out']}"
                  f" / {e['max_life']}  {e['reason']}", flush=True)
            if e["mutation"]:
                print(f"   mutation {e['mutation'][0]}: {e['mutation'][1]}")
        if r["status"] != "success":
            return done(r["status"], level)
        x = use_exit(b, exit)
        frames += x["frames"]
        if x["status"] != "success":
            e["status"], e["reason"] = "fail", "exit: " + x["reason"]
            return done("fail", level)
    s = b.call(cmd="state")
    if not boss or s["level"] != BOSS_LEVEL:
        return done("success", s["level"])
    f = fight_boss(b, loadout=boss_loadout, verbose=verbose)
    frames += f["frames"]
    if verbose:
        print(f" {BOSS_LEVEL:<16} {f['status']:<8} {f['frames']:>6} f, boss left {f['boss_left']:.0%}"
              f", hp lost {f['hp_lost']:.0%}", flush=True)
    return done(f["status"], BOSS_LEVEL, f)
