"""Collision grid -> navigation graph, and A* on it.

Nodes: cells (cx, cy) the hero can stand in (sim.Terrain.standable). Edges, cost in game frames:
- walk to a neighbour on the same row; step up / down one cell
- maneuvers (sim.MANEUVERS: walk off an edge, jump, double jump, drop through a one-way floor, with
  the direction held for k ticks) simulated from "key" nodes: ends of floors, next to walls, and
  every STRIDE-th node of a floor; an edge goes to wherever the simulation comes to rest

- ladders: the foot and the top of each ladder joined both ways
- rolls: a RollZone gap (a wall the hero can only roll through, measured: walking stops at it)
  joins the cells on either side

BasicDoors are passable (the controller opens them with INTERACT); other doors (monster, money,
triggered, rune doors) stay walls. Nodes on spikes cost SPIKE_COST extra.
"""
import heapq
import math
import time

from nav.grid import classify
from nav.sim import MANEUVERS, Terrain, run_maneuver

FRAMES_PER_CELL = 6          # walking: 0.33 cells per 2 frames
STRIDE = 3
SPIKE_COST = 600
ROLL_FRAMES_PER_CELL = 5     # measured 4.3
OPENABLE_DOORS = ("BasicDoor",)


def door_cells(m, entities):
    """Collision cells of the openable doors: the door column above each BasicDoor entity."""
    layers = classify(m["coll"])
    out = set()
    for e in entities:
        if e["cls"] not in OPENABLE_DOORS:
            continue
        for cy in range(e["cy"], e["cy"] - 6, -1):
            if 0 <= cy < m["hei"] and layers["door"][cy, e["cx"]]:
                out.add((e["cx"], cy))
    return out


LADDER_UP_FRAMES = 12        # per cell (measured: 8 cells in 90 frames, top exit included)
LADDER_DOWN_FRAMES = 7


def triggered_door_cells(m, entities):
    """{door entity index: its collision cells} for the doors a pressure plate opens."""
    layers = classify(m["coll"])
    out = {}
    for e in entities:
        if e["cls"] == "TriggeredDoor":
            cells = {(e["cx"], cy) for cy in range(e["cy"], e["cy"] - 6, -1)
                     if 0 <= cy < m["hei"] and layers["door"][cy, e["cx"]]}
            if cells:
                out[e["i"]] = cells
    return out


class NavGraph:
    def __init__(self, m, entities, assume_open=(), verbose=True):
        """assume_open: extra collision cells to treat as open (what-if planning: a triggered
        door before its pressure plate is pressed)."""
        t0 = time.perf_counter()
        self.layers = classify(m["coll"])
        self.doors = door_cells(m, entities) | set(assume_open)
        self.t = Terrain(self.layers, self.doors)
        self.spikes = {(e["cx"], e["cy"]) for e in entities if e["cls"] == "Spikes"}
        t = self.t
        self.nodes = {(cx, cy) for cy in range(2, t.hei - 1) for cx in range(t.wid) if t.standable(cx, cy)}
        self.edges = {n: [] for n in self.nodes}      # n -> [(dst, cost, action)]
        n_sim = 0
        for (cx, cy) in self.nodes:
            for d in (-1, 1):
                if (cx + d, cy) in self.nodes:
                    self._add((cx, cy), (cx + d, cy), FRAMES_PER_CELL, ("walk", d))
                elif (cx + d, cy - 1) in self.nodes and t.is_solid(cx + d, cy):
                    self._add((cx, cy), (cx + d, cy - 1), FRAMES_PER_CELL + 2, ("walk", d))
            if self._is_key(cx, cy):
                seen = set()
                for mv in MANEUVERS:
                    if mv[0] == "drop" and (not t.oneway[cy + 1][cx] or self.layers["ladder"][min(cy + 2, t.hei - 1), cx]):
                        continue          # down + jump over a ladder grabs it: the ladder edge does that
                    if mv[0] == "walkoff" and (cx + mv[1], cy) in self.nodes and (cx + 2 * mv[1], cy) in self.nodes:
                        continue          # not at an edge: walking off happens from the edge node
                    n_sim += 1
                    r = run_maneuver(t, cx, cy, mv)
                    if r is None:
                        continue
                    dst = (r["cx"], r["cy"])
                    if dst == (cx, cy) or dst not in self.nodes or dst in seen:
                        continue
                    seen.add(dst)
                    self._add((cx, cy), dst, 2 * r["ticks"] + 4, mv)
        self._ladder_edges()
        self._roll_edges()
        self.n_sim = n_sim
        self.build_s = time.perf_counter() - t0
        if verbose:
            print(f"nav graph: {len(self.nodes)} nodes, {sum(len(v) for v in self.edges.values())} edges, "
                  f"{n_sim} maneuvers simulated in {self.build_s:.1f} s")

    def _ladder_edges(self):
        """Each vertical run of ladder cells joins the node at its foot and the one standing on top
        of it (the hero snaps onto a ladder from the next column too)."""
        lad = self.layers["ladder"]
        hei, wid = lad.shape
        for cx in range(wid):
            col = lad[:, cx]
            cy = 0
            while cy < hei:
                if not col[cy]:
                    cy += 1
                    continue
                a = cy
                while cy < hei and col[cy]:
                    cy += 1
                z = cy - 1                                    # ladder rows a..z
                bottom = next((n for n in ((cx, z), (cx, z - 1), (cx - 1, z), (cx + 1, z)) if n in self.nodes), None)
                top = next((n for n in ((cx, a - 2), (cx, a - 1)) if n in self.nodes), None)
                if bottom and top and top[1] < bottom[1]:
                    h = bottom[1] - top[1]
                    self._add(bottom, top, h * LADDER_UP_FRAMES + 10, ("ladder", -1, cx))
                    self._add(top, bottom, h * LADDER_DOWN_FRAMES + 10, ("ladder", 1, cx))

    def _roll_edges(self):
        """Each horizontal run of RollZone cells with floor under it joins the nodes left and right
        of it (rolling: about 4.3 frames a cell)."""
        roll, floor = self.layers["roll"], self.layers["floor"]
        hei, wid = roll.shape
        for cy in range(hei - 1):
            cx = 0
            while cx < wid:
                if not (roll[cy, cx] and floor[cy + 1, cx]):
                    cx += 1
                    continue
                a = cx
                while cx < wid and roll[cy, cx] and floor[cy + 1, cx]:
                    cx += 1
                z = cx - 1                                    # roll cells a..z on row cy
                left, right = (a - 1, cy), (z + 1, cy)
                if left in self.nodes and right in self.nodes:
                    cost = (z - a + 3) * ROLL_FRAMES_PER_CELL + 10
                    self._add(left, right, cost, ("roll", 1, z + 1))
                    self._add(right, left, cost, ("roll", -1, a - 1))

    def _is_key(self, cx, cy):
        n = self.nodes
        t = self.t
        if (cx - 1, cy) not in n or (cx + 1, cy) not in n:
            return True
        if (cx - 2, cy) not in n or (cx + 2, cy) not in n:
            return True
        if t.oneway[cy + 1][cx]:
            return True
        return cx % STRIDE == 0

    def _add(self, a, b, cost, action):
        if b in self.spikes or (b[0], b[1] + 1) in self.spikes:
            cost += SPIKE_COST
        self.edges[a].append((b, cost, action))

    def nearest_node(self, cx, cy, max_d=4):
        """The node the hero is on, or the closest one below / around him."""
        if (cx, cy) in self.nodes:
            return (cx, cy)
        best = None
        for dy in range(0, max_d + 1):
            for dx in range(-max_d, max_d + 1):
                for n in ((cx + dx, cy + dy), (cx + dx, cy - dy)):
                    if n in self.nodes:
                        d = abs(dx) + 2 * dy
                        if best is None or d < best[0]:
                            best = (d, n)
        return best[1] if best else None

    def astar(self, start, goals, max_expand=200000):
        """Cheapest path start -> any node in goals: [(node, action into it), ...] from start's
        successor on, or None."""
        goals = set(goals)
        if not goals:
            return None
        gx = sum(g[0] for g in goals) / len(goals)
        gy = sum(g[1] for g in goals) / len(goals)

        def h(n):
            return math.hypot(n[0] - gx, n[1] - gy) * 2.0   # admissible enough: falls are fast

        openh = [(h(start), 0, start)]
        came = {start: None}
        g = {start: 0}
        k = 0
        while openh:
            _, gc, n = heapq.heappop(openh)
            if n in goals:
                path = []
                while came[n] is not None:
                    p, act = came[n]
                    path.append((n, act))
                    n = p
                return path[::-1]
            if gc > g[n]:
                continue
            k += 1
            if k > max_expand:
                return None
            for (b, c, act) in self.edges.get(n, ()):
                nc = gc + c
                if nc < g.get(b, 1e18):
                    g[b] = nc
                    came[b] = (n, act)
                    heapq.heappush(openh, (nc + h(b), nc, b))
        return None

    def reachable(self, start):
        seen = {start}
        stack = [start]
        while stack:
            n = stack.pop()
            for (b, _, _) in self.edges.get(n, ()):
                if b not in seen:
                    seen.add(b)
                    stack.append(b)
        return seen
