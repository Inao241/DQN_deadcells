"""Build decisions of a run, made by a local LLM (llm.py): which items of a level to pick up (and
into which slot, or which stat a scroll raises), which mutation to take in a passage.

    res = collect(b, llm, level, flask)       # at the start of a mob level: choose, walk, pick up
    choose_mutation(b, llm)                   # in a passage, before its exit

The LLM sees the hero (life, stats, what each slot holds, mutations) and the candidates with
what the game says about them (category, name, level, DPS, scaling stats, description) and the
walking cost in frames. It is told how the fight modules use the gear: the melee module only
swings the weapon in slot 0 and fires both skills; the boss is fought with the same gear.
Answers are checked (ids exist, slots / stats valid); anything invalid is dropped.
"""
import json

from modules.navigate import goal_nodes
from nav.graph import NavGraph
from bridge import get_map

STATS = ("brutality", "tactics", "survival")
LETTER = {"B": "brutality", "T": "tactics", "S": "survival"}
DESC_CHARS = 160
# the game data's item group (ItemInfo "group", seen 2026-12-10 over PrisonStart / Promenade / Ramparts
# seeds 1-3): what kind of item it is, for the LLM and for the slot check
GROUP_TYPE = {4: "melee weapon", 5: "ranged weapon", 6: "shield", 0: "turret skill", 1: "grenade skill",
              3: "skill", 7: "amulet", 10: "scroll"}
MAX_PICKS = 6

SYSTEM = """You choose the build of a Dead Cells run that scripted modules play. Difficulty: 1 boss cell.
Route: Prisoners' Quarters -> Promenade of the Condemned -> Ramparts -> Black Bridge, where the boss (the Concierge) is fought with the same gear.
How the modules fight, so pick gear that suits them:
- The melee module walks up to the nearest mob and attacks ONLY with the weapon in slot 0 (key 1), at close range; it rolls under attacks. Weapon slot 0 only takes a "melee weapon". The weapon in slot 1 is never used (bows, thrown weapons and shields do nothing there).
- Skills ("turret skill", "grenade skill", "skill") have their own two slots, 0 and 1, separate from the weapons; both are fired whenever a mob is within 4 cells.
- An "amulet" has one slot of its own.
Stats: each scroll raises one stat by one and adds max life (survival adds the most). An item's damage grows with the stats in its "tiers"; the stats it does not list do not help it.
"cost" is the walking time to the item in frames (60 per second); farther items mean more fights on the way. Crossing a level takes about 10000-30000 frames, so a few thousand frames is a short detour. Scrolls are a run's main source of damage and life: players take every one they can reach.
Item texts are in Chinese (the game's language); "kind" is the game's internal id.
Answer with JSON only."""


def hero_summary(b):
    v = b.call(cmd="inventory")
    info = {g.get("kind"): _short(g) for g in v.get("gear", [])}
    return dict(life=v["life"], max_life=v["maxLife"],
                stats=dict(brutality=v["brutality"], tactics=v["tactics"], survival=v["survival"]),
                weapons=[info.get(k, k) for k in v["weapons"]], skills=[info.get(k, k) for k in v["skills"]],
                mutations=v["perks"])


def _short(it):
    d = {k: it[k] for k in ("kind", "name", "level", "dps", "shield", "tiers") if it.get(k) not in (None, 0, [])}
    d["type"] = GROUP_TYPE.get(it.get("group"), it.get("cat"))
    if it.get("desc"):
        d["desc"] = it["desc"][:DESC_CHARS]
    return d


def scroll_stats(kind):
    """Stats a scroll pedestal offers: AnyUp all three, else the letters of its kind (TSUp)."""
    if kind == "AnyUp":
        return list(STATS)
    return [LETTER[c] for c in kind[:-2] if c in LETTER] if kind and kind.endswith("Up") else []


def candidates(b):
    """Items of the level the hero can walk to, with their cost in frames."""
    # gems and scroll fragments (groups 11, 8) are left out: not gear, and takeitem does not take them
    items = [it for it in b.call(cmd="items")["items"]
             if not it.get("armory") and it["cls"] in ("ItemDrop", "ItemAltar", "UpgradeShrine")
             and it.get("group") in GROUP_TYPE]
    if not items:
        return []
    m, ents = get_map(b), b.call(cmd="entities")["entities"]
    G = NavGraph(m, ents, verbose=False)
    h = b.call(cmd="state")["hero"]
    start = G.nearest_node(h["cx"], h["cy"])
    if start is None:
        return []
    cost = G.costs_from(start)
    out = []
    for it in items:
        goals = goal_nodes(G, {"uid": it["uid"]}, ents)
        c = min((cost[n] for n in goals if n in cost), default=None)
        if c is None:
            continue
        d = _short(it)
        d.update(uid=it["uid"], cost=int(c), cat=it.get("cat"), group=it.get("group"))
        if it["cls"] == "UpgradeShrine" or it.get("group") == 10:
            d["cat"] = "Scroll"
            d["stats"] = scroll_stats(it.get("kind", ""))
        out.append(d)
    return sorted(out, key=lambda d: d["cost"])


def choose_loot(b, llm, level):
    """([{uid, cat, kind, slot, stat, cost}] the LLM wants picked up in this level (checked), its
    reason, the candidates it was shown)."""
    cands = candidates(b)
    if not cands:
        return [], "", []
    hero = hero_summary(b)
    listing = [dict(id=i, **{k: v for k, v in c.items() if k not in ("uid", "cat", "group")}) for i, c in enumerate(cands)]
    user = (f"Level: {level}.\nHero: {json.dumps(hero, ensure_ascii=False)}\n"
            f"Items you can walk to: {json.dumps(listing, ensure_ascii=False)}\n"
            'Which do you pick up? Weapons and skills replace what is in the slot you give (0 or 1: weapon slot for '
            'a weapon, skill slot for a skill); '
            'a scroll needs the stat it raises (one of its "stats"). Leave out what is not worth the walk '
            'or worse than what the hero has.\n'
            'Answer: {"take": [{"id": <id>, "slot": 0 | 1 | null, "stat": "brutality" | "tactics" | "survival" | null}], '
            '"why": "<one sentence>"}')
    ans = llm.ask(SYSTEM, user)
    picks = []
    for t in (ans.get("take") or [])[:MAX_PICKS]:
        try:
            c = cands[int(t["id"])]
        except (KeyError, TypeError, ValueError, IndexError):
            continue
        p = dict(uid=c["uid"], cat=c.get("cat"), kind=c.get("kind"), cost=c["cost"], slot=None, stat=None)
        if c.get("cat") == "Scroll":
            p["stat"] = t.get("stat") if t.get("stat") in c["stats"] else c["stats"][0]
        elif c.get("cat") == "Weapon":
            p["slot"] = 0 if c.get("group") == 4 else 1    # only a melee weapon goes where the module swings
        elif c.get("cat") == "Active":
            p["slot"] = t.get("slot") if t.get("slot") in (0, 1) else 0
        picks.append(p)
    return picks, ans.get("why", ""), cands


def take(b, p):
    """Pick up p (the hero is next to it): scrolls with takescroll, gear with takeitem (no prompt),
    anything else with the interact key."""
    if p["cat"] == "Scroll":
        return b.call(cmd="takescroll", uid=p["uid"], stat=p["stat"])
    if p["cat"] in ("Weapon", "Active", "Talisman"):
        return b.call(cmd="takeitem", uid=p["uid"], slot=p["slot"] or 0)
    return b.call(cmd="interact", uid=p["uid"])


def choose_mutation(b, llm):
    """In a passage: the LLM picks one of the mutation shop's offers (if the hero has < 3), taken
    with takeperk; then the mutation room's door is opened. Returns (perk id or None, why)."""
    pk = b.call(cmd="perks")
    pid, why = None, ""
    if pk["shop"] and len(pk["have"]) < pk.get("max", 3) and pk["offer"]:
        hero = hero_summary(b)
        # the game keeps deprecated mutations (name "已弃用" = deprecated, no description): not offered
        pk["offer"] = [o for o in pk["offer"] if o.get("desc") and o.get("name") != "已弃用"]
        offer = [dict(kind=o["kind"], name=o.get("name"), desc=o["desc"][:DESC_CHARS]) for o in pk["offer"]]
        user = (f"Hero: {json.dumps(hero, ensure_ascii=False)}\n"
                f"Mutations on offer (a passive bonus kept for the run; the hero can hold 3): "
                f"{json.dumps(offer, ensure_ascii=False)}\n"
                'Which one do you take? Answer: {"kind": "<kind of the mutation>", "why": "<one sentence>"}')
        ans = llm.ask(SYSTEM, user)
        kinds = {o.get("kind") for o in pk["offer"]}
        if ans.get("kind") in kinds:
            pid, why = ans["kind"], ans.get("why", "")
            b.call(cmd="takeperk", id=pid)
    b.call(cmd="perkdoor")
    return pid, why


def collect(b, llm, level, flask=None, max_frames=36000, verbose=False, fight=None):
    """Ask the LLM what to pick up here, then walk to each pick (nearest first, fighting the mobs
    on the way: planner/rules.run_level) and take it. Returns {"status": "success" | "dead",
    "frames", "picks", "why", "candidates", "taken": [(kind, slot or stat, result ok)], "trace"}."""
    from planner.rules import run_level
    picks, why, cands = choose_loot(b, llm, level)
    out = dict(status="success", frames=0, picks=picks, why=why, n_candidates=len(cands), taken=[], trace=[])
    if verbose:
        print(f"  loot: {len(cands)} items, LLM takes {[(p['kind'], p['slot'] if p['stat'] is None else p['stat']) for p in picks]}: {why}")
    for p in sorted(picks, key=lambda p: p["cost"]):
        if out["frames"] >= max_frames:
            break
        if not any(e.get("uid") == p["uid"] for e in b.call(cmd="entities")["entities"]):
            continue
        r = run_level(b, target={"uid": p["uid"]}, max_frames=min(18000, max_frames - out["frames"]),
                      verbose=verbose, flask=flask, **({"fight": fight} if fight else {}))
        out["frames"] += r["frames"]
        out["trace"] += r["trace"]
        if r["status"] == "dead":
            out["status"] = "dead"
            return out
        if r["status"] != "success":
            out["taken"].append((p["kind"], p["slot"] if p["stat"] is None else p["stat"], "unreached: " + r["reason"]))
            continue
        try:
            take(b, p)
            ok = True
        except RuntimeError as e:          # the mod's refusal (too far, slot not offered, ...)
            ok = str(e)
        out["taken"].append((p["kind"], p["slot"] if p["stat"] is None else p["stat"], ok))
        if verbose:
            print(f"  take {p['kind']}: {ok}")
    return out
