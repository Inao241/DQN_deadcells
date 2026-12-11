"""Navigate option (L1): get the hero to a target cell / exit / entity, closed loop.

    res = navigate(b, {"exit": "T_Courtyard"})          # or {"cell": [cx, cy]}, {"entity": i}, {"uid": u}

Plans on the level's navigation graph (nav/graph.py), runs one segment at a time
(nav/controller.py) and replans from where the hero really is. An edge that fails twice is dropped
from the graph (and given back, up to MAX_RESTORES times, if nothing else leads on). A target that is cut off by a door a pressure plate opens: the plate first.

stop(hero) -> reason or None, checked every few frames (e.g. "a mob is near"): navigation ends there
with status "interrupted" and that reason.

Result (README section 5): {"status": "success" | "fail" | "timeout" | "interrupted", "frames", "hp_lost" (fraction
of max life),
"replans", "reason", "segments", "log"}.
"""
import math
import time

from bridge import get_map
from nav.controller import Controller, Interrupted
from nav.graph import OPENABLE_DOORS, NavGraph, proximity_doors, triggered_door_cells


MAX_RESTORES = 4


def _entities(b):
    return b.call(cmd="entities")["entities"]


def _doors(ents):
    return [(e["i"], e["cx"], e["cy"]) for e in ents if e["cls"] in OPENABLE_DOORS]


def goal_nodes(G, target, ents):
    """Graph nodes that count as having reached the target."""
    if "cell" in target:
        cx, cy = target["cell"]
        r = target.get("radius", 1)
    else:
        if "exit" in target:
            e = next((e for e in ents if e["dest"] == target["exit"]), None)
            if e is None:
                raise ValueError(f"navigate: no exit to {target['exit']} in this level")
        elif "uid" in target:                     # stable; entity indices shift when one is removed
            e = next((e for e in ents if e.get("uid") == target["uid"]), None)
            if e is None:
                raise ValueError(f"navigate: no entity with uid {target['uid']}")
        else:
            e = next((e for e in ents if e["i"] == target["entity"]), None)
            if e is None:
                raise ValueError(f"navigate: no entity {target['entity']}")
        cx, cy, r = e["cx"], e["cy"], target.get("radius", 1)
    goals = {n for n in G.nodes if abs(n[0] - cx) <= r and n[1] == cy}
    if not goals:                                   # target not on a node: the nearest ones
        near = sorted(G.nodes, key=lambda n: abs(n[0] - cx) + abs(n[1] - cy))[:3]
        goals = {n for n in near if abs(n[0] - cx) + abs(n[1] - cy) <= 4}
    return goals


def navigate(b, target, max_frames=7200, verbose=False, stop=None, _depth=0):
    t0 = time.perf_counter()
    m, ents = get_map(b), _entities(b)
    ctl = Controller(b, doors=_doors(ents), stop=stop, waits=proximity_doors(ents))
    log = ctl.log
    life0 = ctl.hero().life
    G = NavGraph(m, ents, verbose=False)
    goals = goal_nodes(G, target, ents)
    fails = {}
    dropped = []                  # (node, edge) taken out after failing twice
    restores = 0
    pressed = {}                  # plate -> times pressed
    replans = segments = 0

    def result(status, reason=""):
        h = ctl.hero()
        return dict(status=status, frames=ctl.frames, hp_lost=round(max(0, life0 - h.life) / max(1, h.h.get("maxLife", 1)), 3), replans=replans,
                    reason=reason, segments=segments, end=[h.cx, h.cy], wall_s=round(time.perf_counter() - t0, 1),
                    log=log)

    if not goals:
        return result("fail", f"target {target} is not near any standable cell")
    try:
        idle, last_f = 0, -1
        while True:
            if ctl.frames >= max_frames:
                return result("timeout", f"{ctl.frames} frames")
            idle = idle + 1 if ctl.frames == last_f else 0
            last_f = ctl.frames
            if idle >= 20:                                # replanning without the game moving
                raw = ctl.b.call(cmd="state")["hero"]
                log.append(dict(f=ctl.frames, ev="idle", hero=raw))
                return result("fail", f"stuck replanning at ({raw['cx']}, {raw['cy']}) yr {raw['yr']:.3f}")
            h = ctl.settle(240)
            node = G.nearest_node(h.cx, h.cy)
            if node in goals or (h.cx, h.cy) in goals:
                return result("success")
            if node is None:
                return result("fail", f"hero at ({h.cx}, {h.cy}) is on no known cell")
            path = G.astar(node, goals)
            # up to 4: a jump the controller misses 2-3 times in a row (PrisonStart seed 2, the double
            # jump up from (111, 84)) used both restores, then the search fell back on a plate
            if path is None and dropped and restores < MAX_RESTORES:
                # the edges that failed may be the only way on (an unlucky landing): give them back
                for n, e in dropped:
                    G.edges[n].append(e)
                log.append(dict(f=ctl.frames, ev="restore", n=len(dropped)))
                dropped, fails = [], {}
                restores += 1
                continue
            if path is None:
                plate = _plate_for(m, ents, node, goals)
                if plate is None or _depth > 0:
                    return result("fail", f"no path from {node}")
                pressed[plate] = pressed.get(plate, 0) + 1
                if pressed[plate] > 2:
                    return result("fail", f"pressure plate {plate} pressed twice, still no path from {node}")
                log.append(dict(f=ctl.frames, ev="plate", plate=plate))
                sub = navigate(b, {"cell": list(plate), "radius": 0}, max_frames - ctl.frames, verbose, stop, _depth + 1)
                ctl.frames += sub["frames"]
                log.append(dict(f=ctl.frames, ev="plate_done", status=sub["status"]))
                if sub["status"] == "interrupted":
                    return result("interrupted", sub["reason"])
                if sub["status"] != "success":
                    return result("fail", f"pressure plate {plate}: {sub['reason']}")
                ctl.step(frames=40)                       # the door opens
                m, ents = get_map(b), _entities(b)
                ctl.doors, ctl.waits = _doors(ents), proximity_doors(ents)
                G = NavGraph(m, ents, verbose=False)
                goals = goal_nodes(G, target, ents)
                replans += 1
                continue
            first = path[0][1]
            if first[0] != "walk" and (abs(h.x - (node[0] + 0.5)) > 0.25 or (h.cx, h.cy) != node):
                h, st = ctl.align(node[0])                # maneuvers start at rest on the node's centre
                if (h.cx, h.cy) != node:
                    replans += 1
                    continue
            expect = path[0][0]
            h, st, covered = ctl.run_segment(path)
            segments += 1
            expect = path[covered - 1][0]
            got = (h.cx, h.cy)
            if verbose:
                print(f"  {node} --{first[0]}{first[1:]}--> {expect}: at {got} {st} (f {ctl.frames})")
            if got != expect:
                replans += 1
                key = (node, first)
                fails[key] = fails.get(key, 0) + 1
                log.append(dict(f=ctl.frames, ev="miss", frm=node, act=list(map(str, first)), want=expect, got=got))
                if fails[key] >= 2:                       # this edge does not work: drop it
                    dropped += [(node, e) for e in G.edges[node] if e[2] == first]
                    G.edges[node] = [e for e in G.edges[node] if e[2] != first]
    except Interrupted as e:
        return result("interrupted", e.reason)


def plate_pairs(ents):
    """{TriggeredDoor entity index: [(cx, cy) of the PressurePlates that open it]}. The level
    creates each plate together with its door: their entity indices are adjacent (all 6 pairs of
    seeds 4, 20 and 1234; Promenade has doors with a plate on each side, at i - 1 and i + 1);
    otherwise the nearest plate."""
    plates = {e["i"]: (e["cx"], e["cy"]) for e in ents if e["cls"] == "PressurePlate"}
    out = {}
    for d in ents:
        if d["cls"] != "TriggeredDoor" or not plates:
            continue
        mine = [plates[j] for j in (d["i"] + 1, d["i"] - 1) if j in plates]
        out[d["i"]] = mine or [min(plates.values(), key=lambda p: math.hypot(p[0] - d["cx"], p[1] - d["cy"]))]
    return out


def _plate_for(m, ents, node, goals, max_doors=3):
    """The first pressure plate to press on the way from node to the goals: breadth-first over the
    sets of opened triggered doors, each step pressing a plate that is reachable with the doors of
    the set open. None if no set of up to max_doors doors connects node to the goals."""
    doors = triggered_door_cells(m, ents)
    pairs = plate_pairs(ents)
    frontier = [((), None)]                  # (opened door indices, first plate pressed)
    seen = {()}
    for _ in range(max_doors):
        nxt = []
        for opened, first in frontier:
            cells = set().union(*(doors[i] for i in opened)) if opened else set()
            G = NavGraph(m, ents, assume_open=cells, verbose=False)
            for i in doors:
                if i in opened or i not in pairs:
                    continue
                plate = None
                for p in pairs[i]:
                    pn = {n for n in G.nodes if abs(n[0] - p[0]) <= 1 and n[1] == p[1]}
                    if pn and G.astar(node, pn) is not None:
                        plate = p
                        break
                if plate is None:
                    continue
                key = tuple(sorted(opened + (i,)))
                if key in seen:
                    continue
                seen.add(key)
                f = first or plate
                G2 = NavGraph(m, ents, assume_open=cells | doors[i], verbose=False)
                if G2.astar(node, goals) is not None:
                    return f
                nxt.append((key, f))
        frontier = nxt
        if not frontier:
            break
    return None
