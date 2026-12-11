"""Collision grid -> navigation graph, and A* on it.

Nodes: cells (cx, cy) the hero can stand in (sim.Terrain.standable). Edges, cost in game frames:
- walk to a neighbour on the same row; step up / down one cell
- maneuvers (sim.MANEUVERS: walk off an edge, jump, double jump, drop through a one-way floor, with
  the direction held for k ticks) simulated from "key" nodes: ends of floors, next to walls, and
  every STRIDE-th node of a floor; an edge goes to wherever the simulation comes to rest

- ladders: the foot and the top of each ladder joined both ways
- rolls: a RollZone gap (a wall the hero can only roll through, measured: walking stops at it)
  joins the cells on either side
- vines (VineLadder, needs the vine rune: activated with INTERACT it grows up to the ledge above
  and is climbed like a ladder, but it is an entity, not ladder cells): its foot joined to the first
  node above it (Promenade: 12 cells, measured 2026-12-10)
- elevators (an entity, not in the collision grid): the floor next to the shaft at the bottom stop
  and at the top stop joined both ways (T_Roof: 91 cells up in 250 frames, measured 2026-12-10)

BasicDoors are passable (the controller opens them with INTERACT), and so are proximity doors (a
TriggeredDoor no pressure plate goes with: in the passage levels they open as the hero comes near;
the controller waits at them). Other doors (monster, money, plate, rune doors) stay walls. Nodes on
spikes cost SPIKE_COST extra.
"""
import heapq
import math
import time

from nav.grid import classify
from nav.sim import MANEUVERS, Terrain, run_maneuver

FRAMES_PER_CELL = 6          # walking: 0.33 cells per 2 frames
STRIDE = 3
SPIKE_COST = 3000           # frames: 600 still sent paths over spikes (Promenade, 2026-12-10)
SPIKE_NEAR_COST = 300
TRAPS = ("RotatingBall",)   # spiked balls swinging round a pivot (Promenade: 9-51 a hit)
TRAP_R = 5                   # cells round the pivot: 3 let paths pass 2-4 cells from one (51 a hit, seed 1)
TRAP_COST = 1000
ROLL_FRAMES_PER_CELL = 5     # measured 4.3
ELEVATOR_FRAMES_PER_CELL = 3 # measured 2.75, plus waiting for it to come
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


def proximity_doors(entities):
    """TriggeredDoors without a PressurePlate next to them in the entity list (a plate and its door
    are created together, see navigate.plate_pairs): they open when the hero comes near (passage
    levels, measured 2026-12-10). [(entity index, cx, cy)]"""
    plates = {e["i"] for e in entities if e["cls"] == "PressurePlate"}
    return [(e["i"], e["cx"], e["cy"]) for e in entities
            if e["cls"] == "TriggeredDoor" and e["i"] - 1 not in plates and e["i"] + 1 not in plates]


def _column(m, layers, cx, cy):
    return {(cx, y) for y in range(cy, cy - 6, -1) if 0 <= y < m["hei"] and layers["door"][y, cx]}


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
        prox = set().union(*(_column(m, self.layers, cx, cy) for _, cx, cy in proximity_doors(entities)))
        self.doors = door_cells(m, entities) | prox | set(assume_open)
        self.t = Terrain(self.layers, self.doors)
        self.spikes = {(e["cx"], e["cy"]) for e in entities if e["cls"] == "Spikes"}
        self.traps = [(e["cx"], e["cy"]) for e in entities if e["cls"] in TRAPS]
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
        self._elevator_edges(entities)
        self._vine_edges(entities)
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

    def _landing(self, el, cy):
        """The node next to an elevator platform at row cy (beside the shaft, nearest first; at the
        bottom the platform's own cells may be floor)."""
        a, z = el["xLeft"], el["xRight"]
        for x in (a - 1, z + 1, a - 2, z + 2, a - 3, z + 3, a, z):
            if (x, cy) in self.nodes:
                return (x, cy)
        return None

    def _elevator_edges(self, entities):
        for e in entities:
            el = e.get("elev")
            if not el:
                continue
            bottom, top = self._landing(el, el["yBottom"]), self._landing(el, el["yTop"])
            if bottom is None or top is None:
                continue
            cost = (el["yBottom"] - el["yTop"]) * ELEVATOR_FRAMES_PER_CELL + 120
            self._add(bottom, top, cost, ("elevator", e["i"], top[1], top[0]))
            self._add(top, bottom, cost, ("elevator", e["i"], bottom[1], bottom[0]))

    def _vine_edges(self, entities, max_height=30):
        for e in entities:
            if e["cls"] != "VineLadder":
                continue
            cx, cy = e["cx"], e["cy"]
            foot = next((n for n in ((cx, cy), (cx - 1, cy), (cx + 1, cy)) if n in self.nodes), None)
            top = next(((cx, y) for y in range(cy - 2, max(cy - max_height, 1), -1) if (cx, y) in self.nodes), None)
            if foot is None or top is None:
                continue
            h = foot[1] - top[1]
            self._add(foot, top, h * LADDER_UP_FRAMES + 40, ("vine", e["i"], cx, top[1]))
            self._add(top, foot, h * LADDER_DOWN_FRAMES + 40, ("vine", e["i"], cx, foot[1]))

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

    def _hazard(self, b):
        """Extra cost of ending a segment on node b: spikes (30 damage a touch at 1 boss cell),
        next to spikes (landings are off by a cell or so), near a rotating spiked ball."""
        x, y = b
        if b in self.spikes or (x, y + 1) in self.spikes:
            return SPIKE_COST
        c = 0
        if any((x + dx, yy) in self.spikes for dx in (-1, 1) for yy in (y, y + 1)):
            c += SPIKE_NEAR_COST
        if any(abs(x - tx) <= TRAP_R and abs(y - ty) <= TRAP_R for tx, ty in self.traps):
            c += TRAP_COST
        return c

    def _add(self, a, b, cost, action):
        self.edges[a].append((b, cost + self._hazard(b), action))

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

    def costs_from(self, start):
        """{node: cheapest cost in frames from start} for every node reachable from start
        (Dijkstra; prices every item of a level with one search)."""
        dist = {start: 0}
        openh = [(0, start)]
        while openh:
            d, n = heapq.heappop(openh)
            if d > dist[n]:
                continue
            for (b, c, _) in self.edges.get(n, ()):
                nd = d + c
                if nd < dist.get(b, 1e18):
                    dist[b] = nd
                    heapq.heappush(openh, (nd, b))
        return dist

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
