"""n-step replay (uniform or proportional prioritized) for the new DQN and BTR baselines.

States are stored once per transition as uint8 (4, 128, 128) on the CPU (64 KB each); the
next state of transition t is the state of transition t+1, except where an episode ended
(the bootstrap state of a truncated / cut episode is kept separately). A transition is put
in the sum tree (= becomes sampleable) only once its n-step chain is complete: n later
transitions are stored, or its episode ended.

n-step target for transition t (k = steps actually summed, k <= n):
    R = sum_{j<k} gamma^j r_{t+j}
    terminated inside the chain  -> no bootstrap (done = True)
    episode truncated / cut at step t+k-1 -> bootstrap from that step's next state with gamma^k
    otherwise                    -> bootstrap from s_{t+n} with gamma^n
returned as reward, next state, done, and the per-sample discount gamma^k.
"""
import numpy as np


class SumTree:
    def __init__(self, capacity):
        size = 1
        while size < capacity:
            size *= 2
        self.size = size
        self.tree = np.zeros(2 * size, dtype=np.float64)

    def total(self):
        return float(self.tree[1])

    def update(self, idx, values):
        idx = np.asarray(idx, dtype=np.int64) + self.size
        self.tree[idx] = values
        idx = np.unique(idx // 2)
        while idx.size and idx[0] >= 1:
            self.tree[idx] = self.tree[2 * idx] + self.tree[2 * idx + 1]
            if idx[0] == 1:
                break
            idx = np.unique(idx // 2)

    def get(self, idx):
        return self.tree[np.asarray(idx, dtype=np.int64) + self.size]

    def find(self, values):
        values = np.array(values, dtype=np.float64)
        idx = np.ones(values.shape, dtype=np.int64)
        while idx[0] < self.size:
            left = self.tree[2 * idx]
            right = values >= left
            values = np.where(right, values - left, values)
            idx = 2 * idx + right.astype(np.int64)
        return idx - self.size


class NStepReplay:
    def __init__(self, capacity, n=1, gamma=0.99, prioritized=False, alpha=0.6, is_exponent=0.4,
                 eps=1e-6, frame_shape=(4, 128, 128), hp_dim=2, seed=0):
        self.cap, self.n, self.gamma = int(capacity), int(n), float(gamma)
        self.prioritized, self.alpha, self.is_exponent, self.eps = bool(prioritized), alpha, is_exponent, eps
        self.frames = np.zeros((self.cap,) + tuple(frame_shape), dtype=np.uint8)
        self.hp = np.zeros((self.cap, hp_dim), dtype=np.float32)
        self.act = np.zeros(self.cap, dtype=np.int64)
        self.rew = np.zeros(self.cap, dtype=np.float32)
        self.term = np.zeros(self.cap, dtype=bool)
        self.ep_end = np.zeros(self.cap, dtype=bool)
        self.final = {}            # ring index -> (frames, hp) bootstrap state of a truncated/cut episode end
        self.tree = SumTree(self.cap)
        self.t = 0                 # transitions ever stored
        self.pending = []          # logical indices not yet sampleable
        self.max_prio = 1.0
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return min(self.t, self.cap)

    def n_sampleable(self):
        return len(self) - len(self.pending)

    # ------------------------------------------------------------------ adding
    def add(self, obs, action, reward, terminated, truncated, next_obs):
        i = self.t % self.cap
        if self.t >= self.cap:          # overwrite the oldest transition
            self.tree.update([i], [0.0])
            self.final.pop(i, None)
        self.frames[i] = obs["frames"]
        self.hp[i] = obs["hp"]
        self.act[i], self.rew[i] = int(action), float(reward)
        self.term[i] = bool(terminated)
        self.ep_end[i] = bool(terminated or truncated)
        if truncated and not terminated:
            self.final[i] = (np.array(next_obs["frames"], copy=True), np.array(next_obs["hp"], copy=True))
        self.pending.append(self.t)
        self.t += 1
        self._commit(flush=bool(terminated or truncated))

    def cut(self, next_obs):
        """The episode ended without a stored last step (invalid step, quit): end the chain of
        the last stored transition here and bootstrap from next_obs."""
        if self.t == 0:
            return
        i = (self.t - 1) % self.cap
        if not self.ep_end[i]:
            self.ep_end[i] = True
            self.final[i] = (np.array(next_obs["frames"], copy=True), np.array(next_obs["hp"], copy=True))
        self._commit(flush=True)

    def _commit(self, flush):
        ready = self.pending if flush else [p for p in self.pending if p + self.n < self.t]
        if not ready:
            return
        idx = np.array([p % self.cap for p in ready])
        self.tree.update(idx, np.full(len(idx), self._prio_value(self.max_prio) if self.prioritized else 1.0))
        done = set(ready)
        self.pending = [p for p in self.pending if p not in done]

    def _prio_value(self, p):
        return float(p) ** self.alpha

    # ------------------------------------------------------------------ sampling
    def _nstep(self, i):
        R, disc = 0.0, 1.0
        for k in range(self.n):
            j = (i + k) % self.cap
            R += disc * float(self.rew[j])
            disc *= self.gamma
            if self.term[j]:
                return R, j, True, disc, None
            if self.ep_end[j]:
                return R, j, False, disc, self.final[j]
        return R, (i + self.n) % self.cap, False, disc, None

    def sample(self, batch_size, stratified=None):
        total = self.tree.total()
        if total <= 0:
            raise RuntimeError("nothing to sample")
        stratified = self.prioritized if stratified is None else stratified
        if stratified:
            seg = total / batch_size
            vals = (np.arange(batch_size) + self.rng.uniform(0, 1, batch_size)) * seg
        else:
            vals = self.rng.uniform(0, total, batch_size)
        idx = self.tree.find(np.minimum(vals, np.nextafter(total, 0)))
        prios = self.tree.get(idx)
        bad = prios <= 0                      # float edge case: landed on an empty leaf
        if bad.any():
            ok = np.flatnonzero(self.tree.get(np.arange(self.cap)) > 0)
            idx[bad] = self.rng.choice(ok, int(bad.sum()))
            prios = self.tree.get(idx)
        B = batch_size
        nf = np.empty((B,) + self.frames.shape[1:], dtype=np.uint8)
        nh = np.empty((B, self.hp.shape[1]), dtype=np.float32)
        rew = np.empty(B, dtype=np.float32)
        done = np.empty(B, dtype=bool)
        disc = np.empty(B, dtype=np.float32)
        for b, i in enumerate(idx):
            R, j, d, g, fin = self._nstep(int(i))
            rew[b], done[b], disc[b] = R, d, g
            if fin is not None:
                nf[b], nh[b] = fin
            else:
                nf[b], nh[b] = self.frames[j], self.hp[j]   # j: s_{t+n}; for a terminal, any (masked)
        if self.prioritized:
            probs = prios / total
            w = (self.n_sampleable() * probs) ** (-self.is_exponent)
            w = w / w.max()
        else:
            w = np.ones(B)
        return dict(idx=idx, frames=self.frames[idx], hp=self.hp[idx], action=self.act[idx], reward=rew,
                    next_frames=nf, next_hp=nh, done=done, discount=disc, weights=w.astype(np.float32))

    def update_priorities(self, idx, prios):
        if not self.prioritized:
            return
        prios = np.asarray(prios, dtype=np.float64) + self.eps
        self.max_prio = max(self.max_prio, float(prios.max()))
        live = self.tree.get(idx) > 0            # don't revive a slot overwritten since sampling
        self.tree.update(np.asarray(idx)[live], prios[live] ** self.alpha)

    # ------------------------------------------------------------------ resume
    def state_dict(self):
        n = len(self)
        return dict(cap=self.cap, t=self.t, pending=list(self.pending), max_prio=self.max_prio,
                    frames=self.frames[:n], hp=self.hp[:n], act=self.act[:n], rew=self.rew[:n],
                    term=self.term[:n], ep_end=self.ep_end[:n], final=self.final,
                    tree=self.tree.tree.copy(), rng=self.rng.bit_generator.state)

    def load_state_dict(self, st):
        assert st["cap"] == self.cap, "replay capacity changed"
        n = len(st["act"])
        self.t, self.pending, self.max_prio = st["t"], list(st["pending"]), st["max_prio"]
        self.frames[:n], self.hp[:n], self.act[:n], self.rew[:n] = st["frames"], st["hp"], st["act"], st["rew"]
        self.term[:n], self.ep_end[:n], self.final = st["term"], st["ep_end"], dict(st["final"])
        self.tree.tree[:] = st["tree"]
        self.rng.bit_generator.state = st["rng"]
