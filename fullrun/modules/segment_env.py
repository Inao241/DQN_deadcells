"""Route segment environment: get to a point further along the route, past mobs (FightMobs and
Navigate in one learned policy: the policy decides itself whether to fight or to get past).

    env = SegmentEnv(b, seed=0)
    obs = env.reset()          # StateMobEnv's observation + "goal" (GOAL_DIM,)
    obs, r, terminated, truncated, info = env.step(a)      # a in [0, 21), 6 game frames

An episode: a real mob level (PrisonStart, Promenade, Ramparts) of a random seed with random
early-game gear (as modules/mob_env), the hero put on the level's route to the exit (planner/route.py)
APPROACH frames of path before a live mob, the target AFTER frames of path beyond the mob (or the
exit, if nearer). Path costs are the navigation graph's (nav/graph.py, frames).

Goal features (the policy is goal-conditioned: at run time the planner moves the target along the
route): target (dx, dy), path cost to go, on a graph node, the shortest path's next waypoints
(WAYPOINTS frames ahead: dx, dy) and its first edge (kind one-hot, direction).

Reward per step:
    PROGRESS_W x (path cost to go before - after) / PROGRESS_NORM    (potential-based shaping)
  + DEALT_W x damage dealt (each mob's life lost / its max life)
  - HP_WEIGHT x life lost / max life - STEP_COST
  + ARRIVE_BONUS on reaching the target; - DEATH_COST on a death; - LOST_COST when the target
    can no longer be reached from where the hero is (fell somewhere with no way back).
The path cost to go is taken on the node the hero stands on (in the air: the last one).

Ends: arrived / dead / lost (terminated), or after max(MIN_STEPS, TIME_FACTOR x the start's path
cost) steps (truncated). Openable doors (BasicDoor: the policy has no interact key) are opened by
the env when the hero comes next to one, as the navigation controller does.
"""
import heapq
import math

import numpy as np

from bridge import get_map, grid_digest
from modules.mob_env import Encounter
from modules.state_env import STEP_FRAMES, StateMobEnv
from modules.state_obs import SCALE
from nav.graph import OPENABLE_DOORS, NavGraph

LEVEL_EXIT = {"PrisonStart": "T_Courtyard", "PrisonCourtyard": "T_Roof", "PrisonRoof": "T_Bridge"}
APPROACH = (40, 160)          # frames of path from the start to the mob
AFTER = (60, 240)             # frames of path from the mob on to the target
ON_ROUTE = 1.15               # start -> mob -> exit at most this x start -> exit: the mob is on the way
ARRIVE_R = 1                  # cells (x, same row) of the target node that count as arrived
WAYPOINTS = (12, 30, 60, 120) # frames of path ahead
EDGE_KINDS = ("walk", "walkoff", "jump", "double", "drop", "ladder", "roll", "other")
GOAL_DIM = 3 + 1 + 2 * len(WAYPOINTS) + len(EDGE_KINDS) + 1
GOAL_CLIP = 4.0

PROGRESS_NORM = 150.0         # frames of path (25 cells of walking)
PROGRESS_W = 1.0
DEALT_W = 0.3
HP_WEIGHT = 2.0
STEP_COST = 0.002
ARRIVE_BONUS = 1.0
DEATH_COST = 3.0
LOST_COST = 1.0
LOST_STEPS = 10             # steps in a row on ground the target cannot be reached from
MIN_STEPS = 400               # 40 s
TIME_FACTOR = 4.0             # x the start's path cost in steps (STEP_FRAMES each)
EPISODES_PER_LEVEL = 8

_graphs = {}


class LevelGraph:
    """The navigation graph of a level, reversed, and the path costs to the route's exit."""

    def __init__(self, m, ents, exit_dest):
        self.G = NavGraph(m, ents, verbose=False)
        self.rev = {n: [] for n in self.G.nodes}
        for a, es in self.G.edges.items():
            for (b, c, act) in es:
                self.rev[b].append((a, c, act))
        e = next((e for e in ents if e.get("dest") == exit_dest), None)
        self.exit = None
        self.to_exit = {}
        if e is not None:
            goals = [n for n in self.G.nodes if abs(n[0] - e["cx"]) <= 1 and n[1] == e["cy"]]
            if not goals:
                goals = sorted(self.G.nodes, key=lambda n: abs(n[0] - e["cx"]) + abs(n[1] - e["cy"]))[:3]
            self.exit = goals[0]
            self.to_exit = self.costs_to(goals)

    def costs_to(self, goals):
        """{node: cheapest path cost (frames) from node to any of goals} (Dijkstra on the reversed graph)."""
        dist = {g: 0 for g in goals}
        openh = [(0, g) for g in goals]
        heapq.heapify(openh)
        while openh:
            d, n = heapq.heappop(openh)
            if d > dist[n]:
                continue
            for (a, c, _) in self.rev.get(n, ()):
                nd = d + c
                if nd < dist.get(a, 1e18):
                    dist[a] = nd
                    heapq.heappush(openh, (nd, a))
        return dist

    def next_hop(self, n, dist):
        """(next node, edge action) on the cheapest path from n under the cost-to-go field dist."""
        best = None
        for (b, c, act) in self.G.edges.get(n, ()):
            if b in dist:
                v = c + dist[b]
                if best is None or v < best[0]:
                    best = (v, b, act)
        return (best[1], best[2]) if best else (None, None)

    def waypoints(self, n, dist, marks):
        """The nodes reached after each of `marks` (ascending) frames of the cheapest path from n
        (its end once it ends), and the path's first edge."""
        out, first, spent = [], None, 0.0
        for f in marks:
            while spent < f and dist.get(n, 0) > 0:
                b, act = self.next_hop(n, dist)
                if b is None:
                    break
                first = first or act
                spent += max(1.0, dist[n] - dist[b])
                n = b
            out.append(n)
        return out, first

    def walk(self, n, dist, frames):
        """The node reached after `frames` of the cheapest path from n (or its end), and the first edge."""
        first, spent = None, 0.0
        while spent < frames and dist.get(n, 0) > 0:
            b, act = self.next_hop(n, dist)
            if b is None:
                break
            if first is None:
                first = act
            spent += dist[n] - dist[b] if dist[n] > dist[b] else 1
            n = b
        return n, first


def _edge_onehot(act):
    v = np.zeros(len(EDGE_KINDS) + 1, np.float32)
    if act is None:
        return v
    k = act[0] if act[0] in EDGE_KINDS else "other"
    v[EDGE_KINDS.index(k)] = 1.0
    v[-1] = float(act[1]) if k in ("walk", "walkoff", "jump", "double", "drop", "roll") else 0.0
    return v


class SegmentEnv(StateMobEnv):
    def __init__(self, b, seed=0, episodes_per_level=EPISODES_PER_LEVEL, **kw):
        super().__init__(b, seed=seed, episodes_per_level=episodes_per_level, **kw)
        self.lg = None
        self.off = 0
        self.doors = []
        self.to_T = {}
        self.target = None
        self.node = None
        self.d_now = 0.0

    # ------------------------------------------------------------------ level / placement
    def _press_plates(self, m, ents):
        """Open the level's plate doors (Promenade: the way to the Ramparts exit is a plate door and an
        elevator): walk onto every PressurePlate from 2 cells beside it (put there, the hero does not
        press it). Returns the map and entities after. Without this the exit was reachable from ~100 of
        ~2100 graph nodes; after, from ~1800 (seeds 1234, 77; 2026-12-11)."""
        plates = [(e["cx"], e["cy"]) for e in ents if e["cls"] == "PressurePlate"]
        if not plates:
            return m, ents
        G = NavGraph(m, ents, verbose=False)
        for (px, py) in plates:
            for d in (-1, 1):
                if (px - 2 * d, py) in G.nodes:
                    self.b.call(cmd="place", cx=px - 2 * d, cy=py)
                    self.b.step(frames=10)
                    self.b.call(cmd="act", segments=[dict(down=[39 if d == 1 else 37], frames=14)], capture=0)
                    self.b.step(frames=30)
                    break
        self.b.call(cmd="release")
        return get_map(self.b), self.b.call(cmd="entities")["entities"]

    def _on_new_level(self, m, ents):
        m, ents = self._press_plates(m, ents)
        super()._on_new_level(m, ents)
        key = (grid_digest(m), self.level)
        if key not in _graphs:
            _graphs[key] = LevelGraph(m, ents, LEVEL_EXIT[self.level])
        self.lg = _graphs[key]
        self.doors = [(e["i"], e["cx"], e["cy"]) for e in ents if e["cls"] in OPENABLE_DOORS]

    def _spot(self):
        """(start node, target node, mob) for a segment through an untried live mob on the route, or None."""
        lg = self.lg
        if not lg.to_exit:
            return None
        mobs = self.b.call(cmd="mobs", r=10000)["mobs"]
        self.rng.shuffle(mobs)
        for m in mobs:
            if m["uid"] in self.tried:
                continue
            self.tried.add(m["uid"])
            M = lg.G.nearest_node(int(m["x"]), int(m["y"] - 0.01), max_d=2)
            if M is None or M not in lg.to_exit:
                continue
            to_M = lg.costs_to([M])
            ex = lg.to_exit
            starts = [n for n, d in to_M.items() if APPROACH[0] <= d <= APPROACH[1] and n in ex
                      and d + ex[M] <= ON_ROUTE * ex[n] and ex[n] > ex[M]]
            if not starts:
                continue
            S = starts[int(self.rng.integers(len(starts)))]
            after = float(self.rng.uniform(*AFTER))
            T, _ = lg.walk(M, ex, after)
            if T == M:
                continue
            return S, T, m
        return None

    def reset(self):
        b = self.b
        b.call(cmd="release")
        for _ in range(20):
            if self.level is None or self.left_here <= 0:
                self._new_level()
            found = self._spot()
            if found is not None:
                break
            self.left_here = 0
        else:
            raise RuntimeError("segment env: no segment in 20 levels")
        S, T, mob = found
        self.left_here -= 1
        self.target = T
        self.to_T = self.lg.costs_to([n for n in self.lg.G.nodes if abs(n[0] - T[0]) <= ARRIVE_R and n[1] == T[1]])
        b.call(cmd="place", cx=S[0], cy=S[1])
        h = b.call(cmd="state")["hero"]
        b.call(cmd="heal", v=h["maxLife"])
        b.step(frames=8)
        self.node = S
        self.d_now = float(self.to_T.get(S, 0.0))
        self.off = 0
        r, make_obs = self._first_obs()
        self.enc = Encounter(b)
        self.steps = 0
        self.d0 = self.d_now if math.isfinite(self.d_now) else float(self.to_T.get(S, 0.0))
        self.max_steps_ep = int(max(MIN_STEPS, TIME_FACTOR * self.d0 / STEP_FRAMES))
        self.opened = set()
        self.ep_info = dict(level=self.level, level_seed=self.level_seed, gear=self.gear["items"],
                            scrolls=(self.gear["brutality"], self.gear["tactics"], self.gear["survival"]),
                            target=mob["cls"], start=list(S), goal=list(T), d0=round(self.d0))
        return make_obs()

    # ------------------------------------------------------------------ observation
    def _track(self, hero):
        """Update the hero's node (on the ground only) and the path cost to go."""
        on = hero.get("ground", 1) < 0.05 and abs(hero.get("dy", 0)) < 1e-6
        n = self.lg.G.nearest_node(hero["cx"], hero["cy"], max_d=1) if on else None
        if n is not None:
            self.node = n
            if n in self.to_T:
                self.d_now = float(self.to_T[n])
            else:
                self.d_now = math.inf
        return n is not None

    def _obs(self, hero):
        o = super()._obs(hero)
        on = self._track(hero) if self.to_T else False
        o["goal"] = self._goal(hero, on)
        return o

    def _goal(self, hero, on):
        g = np.zeros(GOAL_DIM, np.float32)
        if self.target is None:
            return g
        hx, hy = hero["cx"] + hero["xr"], hero["cy"] + hero["yr"]
        c = GOAL_CLIP
        g[0] = np.clip((self.target[0] + 0.5 - hx) / SCALE, -c, c)
        g[1] = np.clip((self.target[1] + 1.0 - hy) / SCALE, -c, c)
        g[2] = min(self.d_now / PROGRESS_NORM, c) if math.isfinite(self.d_now) else c
        g[3] = float(on)
        k = 4
        first = None
        if self.node in self.to_T:
            pts, first = self.lg.waypoints(self.node, self.to_T, WAYPOINTS)
            for n in pts:
                g[k] = np.clip((n[0] + 0.5 - hx) / SCALE, -c, c)
                g[k + 1] = np.clip((n[1] + 1.0 - hy) / SCALE, -c, c)
                k += 2
        else:
            k += 2 * len(WAYPOINTS)
        g[k:] = _edge_onehot(first)
        return g

    # ------------------------------------------------------------------ step
    def _open_doors(self, hero):
        d = hero["dir"]
        for (i, cx, cy) in self.doors:
            if i in self.opened:
                continue
            if 0 <= (cx - hero["cx"]) * d <= 2 and hero["cy"] - 1 <= cy <= hero["cy"] + 4:
                r = self.b.call(cmd="interact", i=i)
                if r.get("done"):
                    self.opened.add(i)

    def step(self, a):
        d_before = self.d_now
        r, make_obs = self._act(a)
        self.steps += 1
        dealt, lost, died, _ = self.enc.update(r)
        obs = make_obs()
        d_after = self.d_now
        hero = self.raw_hero
        arrived = (not died and self.node is not None and abs(self.node[0] - self.target[0]) <= ARRIVE_R
                   and self.node[1] == self.target[1])
        self.off = self.off + 1 if not math.isfinite(d_after) else 0
        is_lost = not died and not arrived and self.off >= LOST_STEPS
        prog = 0.0
        if math.isfinite(d_before) and math.isfinite(d_after):
            prog = PROGRESS_W * (d_before - d_after) / PROGRESS_NORM
        rew = (prog + DEALT_W * dealt - HP_WEIGHT * lost - STEP_COST
               + (ARRIVE_BONUS if arrived else 0.0) - (DEATH_COST if died else 0.0) - (LOST_COST if is_lost else 0.0))
        term = died or arrived or is_lost
        trunc = not term and self.steps >= self.max_steps_ep
        info = {}
        if term or trunc:
            self.b.call(cmd="release")
            e = self.enc
            info = dict(self.ep_info, outcome="dead" if died else "arrived" if arrived else "lost" if is_lost else "timeout",
                        steps=self.steps, kills=e.kills, dealt=round(e.dealt, 3),
                        hp_lost=round((e.life0 - e.life) / e.max_life, 3),
                        progress=round(1 - (d_after / self.d0 if self.d0 and math.isfinite(d_after) else 1), 3))
        elif self.doors and hero:
            self._open_doors(hero)
        return obs, float(rew), term, trunc, info
