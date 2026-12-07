"""Shared pieces for the ablation experiments (train_ablation.py / evaluate.py).

Everything game-specific is still done by the original lib/ modules
(GetScreen, Actions, env, GetHp); this file only adds:
  - switchable Double DQN / PER / Dueling
  - seeding
  - per-episode CSV logging with latency breakdown
  - per-hit damage-event logging (+ optional frame snapshots)
"""
# Anaconda numpy (MKL) and PyTorch each ship libiomp5md.dll; without this the process aborts with "OMP: Error #15"
import os as _os
_os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import collections
import csv
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import DQN_action, DQN_move

# Max HP is not hardcoded: GameSession.reset() takes the HP read right after entering
# the boss room as the max for that episode (player HP is set by hand, so it can change).
N_MOVES = 3
N_ACTIONS = 5
# Index order must match lib/Actions.py
ACTION_NAMES = ["attack", "shield", "roll", "jump", "none"]
MOVE_NAMES = ["left", "right", "stay"]
DEFENSIVE_ACTIONS = {1, 2}  # shield, roll


# --------------------------------------------------------------------------- utils
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def epsilon_at(step, cfg):
    return cfg["eps_end"] + (cfg["eps_start"] - cfg["eps_end"]) * math.exp(-1.0 * step / cfg["eps_decay"])


def beta_at(step, cfg):
    frac = step / cfg["beta_decay"]
    return min(frac * cfg["beta_end"] + (1 - frac) * cfg["beta_start"], cfg["beta_end"])


class CsvLogger:
    """Append rows to a CSV; header is written once. Flushes every row so a
    crash never loses data."""

    def __init__(self, path, fieldnames):
        self.path = path
        self.fieldnames = fieldnames
        new = not os.path.exists(path)
        self.f = open(path, "a", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=fieldnames, extrasaction="ignore")
        if new:
            self.w.writeheader()
            self.f.flush()

    def write(self, row):
        self.w.writerow(row)
        self.f.flush()

    def close(self):
        self.f.close()


# --------------------------------------------------------------------------- replay
Experience = collections.namedtuple(
    "Experience",
    ["state", "move", "action", "reward", "done", "new_state",
     "boss", "new_boss", "player", "new_player"],
)


class ReplayBuffer:
    """Uniform or proportional prioritized replay (Schaul et al. 2016).

    Like the original code, the move head and the action head keep separate
    priorities and are sampled separately."""

    def __init__(self, capacity, prioritized, alpha, min_prob, device):
        self.buffer = collections.deque(maxlen=capacity)
        self.prio = {"move": collections.deque(maxlen=capacity),
                     "action": collections.deque(maxlen=capacity)}
        self.prioritized = prioritized
        self.alpha = alpha
        self.min_prob = min_prob
        self.device = device
        self.max_td = {"move": 1.0, "action": 1.0}

    def __len__(self):
        return len(self.buffer)

    def append(self, exp):
        self.buffer.append(exp)
        # new transitions get the current max priority so they are seen at least once
        self.prio["move"].append(self.max_td["move"])
        self.prio["action"].append(self.max_td["action"])

    def sample(self, batch_size, beta, head):
        n = len(self.buffer)
        if self.prioritized:
            td = np.asarray(self.prio[head], dtype=np.float64)
            p = (td + self.min_prob) ** self.alpha
            probs = p / p.sum()
            idx = np.random.choice(n, batch_size, replace=True, p=probs)
            w = (n * probs[idx]) ** (-beta)
            w = w / w.max()
        else:
            idx = np.random.randint(0, n, size=batch_size)
            w = np.ones(batch_size)
        exps = [self.buffer[i] for i in idx]
        d = self.device
        batch = dict(
            state=torch.stack([e.state for e in exps]).to(d),
            move=torch.tensor([e.move for e in exps], dtype=torch.int64, device=d),
            action=torch.tensor([e.action for e in exps], dtype=torch.int64, device=d),
            reward=torch.tensor([e.reward for e in exps], dtype=torch.float32, device=d),
            done=torch.tensor([e.done for e in exps], dtype=torch.float32, device=d),
            new_state=torch.stack([e.new_state for e in exps]).to(d),
            boss=torch.tensor([[e.boss] for e in exps], dtype=torch.float32, device=d),
            new_boss=torch.tensor([[e.new_boss] for e in exps], dtype=torch.float32, device=d),
            player=torch.tensor([[e.player] for e in exps], dtype=torch.float32, device=d),
            new_player=torch.tensor([[e.new_player] for e in exps], dtype=torch.float32, device=d),
        )
        return batch, idx, torch.tensor(w, dtype=torch.float32, device=d)

    def update_priorities(self, head, idx, td):
        if not self.prioritized:
            return
        q = self.prio[head]
        for i, t in zip(idx, td):
            q[i] = float(t)
        self.max_td[head] = max(self.max_td[head], float(np.max(td)))


# --------------------------------------------------------------------------- learner
class Learner:
    """Two-headed (factored) agent from the original code: the action net picks
    one of 5 actions, the move net picks one of 3 moves conditioned on that
    action. Double / Dueling / PER are switchable."""

    def __init__(self, cfg, device):
        self.cfg = cfg
        self.device = device
        du = bool(cfg["dueling"])
        self.action_net = DQN_action(N_ACTIONS, dueling=du).to(device)
        self.action_tgt = DQN_action(N_ACTIONS, dueling=du).to(device)
        self.move_net = DQN_move(N_MOVES, dueling=du).to(device)
        self.move_tgt = DQN_move(N_MOVES, dueling=du).to(device)
        self.action_tgt.load_state_dict(self.action_net.state_dict())
        self.move_tgt.load_state_dict(self.move_net.state_dict())
        self.action_opt = torch.optim.Adam(self.action_net.parameters(), lr=cfg["lr"], amsgrad=True)
        self.move_opt = torch.optim.Adam(self.move_net.parameters(), lr=cfg["lr"], amsgrad=True)
        self.criterion = nn.SmoothL1Loss(reduction="none")
        self.updates = 0

    def _onehot(self, a):
        return F.one_hot(a, N_ACTIONS).float()

    @torch.no_grad()
    def act(self, state, boss_frac, player_frac):
        d = self.device
        s = state.unsqueeze(0).to(d)
        b = torch.tensor([[boss_frac]], dtype=torch.float32, device=d)
        p = torch.tensor([[player_frac]], dtype=torch.float32, device=d)
        action = int(self.action_net(s, b, p).argmax(1)[0])
        oh = self._onehot(torch.tensor([action], device=d))
        move = int(self.move_net(s, oh).argmax(1)[0])
        return move, action

    @torch.no_grad()
    def act_with_q(self, state, boss_frac, player_frac):
        """Same greedy choice as act(), plus the online nets' Q-values (for the eval step log):
        q_action = Q of all 5 actions, q_move = Q of the 3 moves given the chosen action."""
        d = self.device
        s = state.unsqueeze(0).to(d)
        b = torch.tensor([[boss_frac]], dtype=torch.float32, device=d)
        p = torch.tensor([[player_frac]], dtype=torch.float32, device=d)
        qa = self.action_net(s, b, p)[0]
        action = int(qa.argmax())
        qm = self.move_net(s, self._onehot(torch.tensor([action], device=d)))[0]
        return int(qm.argmax()), action, qa.cpu().tolist(), qm.cpu().tolist()

    @torch.no_grad()
    def _next_action(self, bt, use_online):
        net = self.action_net if use_online else self.action_tgt
        return net(bt["new_state"], bt["new_boss"], bt["new_player"]).argmax(1)

    def _action_loss(self, bt, w):
        q = self.action_net(bt["state"], bt["boss"], bt["player"]).gather(
            1, bt["action"].unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            if self.cfg["double"]:
                # Double DQN: online net picks a', target net evaluates it (on s')
                a_next = self._next_action(bt, use_online=True)
                q_next = self.action_tgt(bt["new_state"], bt["new_boss"], bt["new_player"]).gather(
                    1, a_next.unsqueeze(1)).squeeze(1)
            else:
                q_next = self.action_tgt(bt["new_state"], bt["new_boss"], bt["new_player"]).max(1).values
            y = bt["reward"] + self.cfg["gamma"] * (1.0 - bt["done"]) * q_next
        loss = (self.criterion(q, y) * w).sum()
        return loss, (y - q).abs().detach().cpu().numpy()

    def _move_loss(self, bt, w):
        q = self.move_net(bt["state"], self._onehot(bt["action"])).gather(
            1, bt["move"].unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            # The move head at s' is conditioned on the action the policy would
            # take at s' (not on the action taken at s).
            a_next = self._next_action(bt, use_online=bool(self.cfg["double"]))
            oh_next = self._onehot(a_next)
            if self.cfg["double"]:
                m_next = self.move_net(bt["new_state"], oh_next).argmax(1)
                q_next = self.move_tgt(bt["new_state"], oh_next).gather(1, m_next.unsqueeze(1)).squeeze(1)
            else:
                q_next = self.move_tgt(bt["new_state"], oh_next).max(1).values
            y = bt["reward"] + self.cfg["gamma"] * (1.0 - bt["done"]) * q_next
        loss = (self.criterion(q, y) * w).sum()
        return loss, (y - q).abs().detach().cpu().numpy()

    def optimize(self, buffer, beta):
        bs = self.cfg["batch_size"]
        if len(buffer) < bs:
            return None
        bm, im, wm = buffer.sample(bs, beta, "move")
        ba, ia, wa = buffer.sample(bs, beta, "action")
        loss_m, td_m = self._move_loss(bm, wm)
        loss_a, td_a = self._action_loss(ba, wa)

        self.move_opt.zero_grad()
        loss_m.backward()
        nn.utils.clip_grad_value_(self.move_net.parameters(), 5)
        self.move_opt.step()

        self.action_opt.zero_grad()
        loss_a.backward()
        nn.utils.clip_grad_value_(self.action_net.parameters(), 5)
        self.action_opt.step()

        buffer.update_priorities("move", im, td_m)
        buffer.update_priorities("action", ia, td_a)
        self._soft_update()
        self.updates += 1
        return dict(loss_move=loss_m.item(), loss_action=loss_a.item(),
                    td_move=float(td_m.mean()), td_action=float(td_a.mean()))

    @torch.no_grad()
    def _soft_update(self):
        tau = self.cfg["tau"]
        for tgt, net in ((self.move_tgt, self.move_net), (self.action_tgt, self.action_net)):
            for tp, p in zip(tgt.parameters(), net.parameters()):
                tp.mul_(1 - tau).add_(p, alpha=tau)

    def save(self, path, extra=None):
        torch.save(dict(
            action_net=self.action_net.state_dict(), action_tgt=self.action_tgt.state_dict(),
            move_net=self.move_net.state_dict(), move_tgt=self.move_tgt.state_dict(),
            action_opt=self.action_opt.state_dict(), move_opt=self.move_opt.state_dict(),
            updates=self.updates, cfg=self.cfg, extra=extra or {}), path)

    def save_policy(self, path, extra=None):
        """Online nets only (snapshots/): enough for evaluate.py, ~1/3 the size of save()."""
        torch.save(dict(action_net=self.action_net.state_dict(), move_net=self.move_net.state_dict(),
                        updates=self.updates, cfg=self.cfg, extra=extra or {}), path)

    def full_state(self):
        """Everything needed to continue training exactly (resume.pt): nets, target nets,
        Adam state and the update counter."""
        return dict(action_net=self.action_net.state_dict(), action_tgt=self.action_tgt.state_dict(),
                    move_net=self.move_net.state_dict(), move_tgt=self.move_tgt.state_dict(),
                    action_opt=self.action_opt.state_dict(), move_opt=self.move_opt.state_dict(),
                    updates=self.updates)

    def load_full_state(self, st):
        for k in ("action_net", "action_tgt", "move_net", "move_tgt", "action_opt", "move_opt"):
            getattr(self, k).load_state_dict(st[k])
        self.updates = st["updates"]

    def load(self, path):
        ck = torch.load(path, map_location=self.device)
        self.action_net.load_state_dict(ck["action_net"])
        self.move_net.load_state_dict(ck["move_net"])
        self.action_tgt.load_state_dict(ck.get("action_tgt", ck["action_net"]))
        self.move_tgt.load_state_dict(ck.get("move_tgt", ck["move_net"]))
        return ck


# --------------------------------------------------------------------------- game
StepResult = collections.namedtuple(
    "StepResult",
    ["reward", "done", "win", "prev_state", "new_state", "prev_player_hp", "new_player_hp",
     "prev_boss_hp", "new_boss_hp", "damage_taken", "t_env", "t_capture", "boss_max_hp", "interrupted"],
    defaults=(False,),
)
# interrupted = screen capture was lost at some point in this episode (screen locked, monitor
# off...): the game kept running without the agent, so the episode is ended and not learned from.

# lib/env.py calls it a win as soon as the boss HP reads <= 1. A real kill always comes
# from a low boss HP (one hit is ~0.2-0.6% of the boss's max), so a "win" straight from
# above this fraction - or in the first 3 steps of an episode - is a failed boss HP read.
GLITCH_WIN_MIN_PREV_BOSS_FRAC = 0.05


def is_glitch_win(res, steps_so_far):
    """True if this step's win is really a boss-HP read failure (don't learn from it)."""
    if not res.win:
        return False
    if steps_so_far < 3:
        return True
    return res.prev_boss_hp > GLITCH_WIN_MIN_PREV_BOSS_FRAC * max(res.boss_max_hp or 1, 1)


# --------------------------------------------------------------------------- reward
# "orig": lib/env.py's reward, unchanged (boss damage/2000*3, player damage/1000*5 capped,
#   +0.1 for shield/roll/jump when not hit, -0.01 per step, -10 death, +100 win, clip +-5).
# "race" (default since 2026-10-31): with b, p = boss / player HP as a fraction of this
#   episode's max HP,
#       r_t = 100 * [(b_{t-1} - b_t) - lambda * (p_{t-1} - p_t)]  (+ win_bonus on a real win).
#   Summed over an episode (gamma = 1) this telescopes to 100 * [(1 - b_T) - lambda * (1 - p_T)]:
#   a loss scores 100 * (1 - boss HP left) - 100 * lambda, linear in the paper's main metric. With
#   lambda = 1 and no win bonus a loss is -100 * (boss HP left) and a win +100 * (player HP left),
#   so the sign of the return is the outcome; with other lambdas it is not (a loss can be positive)
#   and returns can't be compared across lambdas. No dodge bonus, no time penalty, and the
#   boss's varying max HP (205k-247k) no longer changes how much a kill is worth.
REWARD_MODES = ("orig", "race")
RACE_SCALE = 100.0
RACE_MAX_BOSS_STEP = 0.05    # one real hit is 0.2-0.6% of the boss: a bigger one-step change is a misread
RACE_MAX_PLAYER_STEP = 0.30  # biggest real hit in the old runs: 1686 HP = 11% of 15482
# runs started before these settings existed used lib/env.py's reward
LEGACY_CONFIG = {"reward": "orig", "reward_lambda": 1.0, "reward_win_bonus": 0.0,
                 "enrage_start_prob": 0.0, "enrage_start_frac": 0.31, "backend": "screen"}

# --------------------------------------------------------------------------- env backends
# "screen": the original env (real-time game, keys sent to the window, screen grab, HP read from
#           memory), GameSession below.
# "mod":    the lockstep env through the RLBridge mod (dcmod/), lib/mod_env.ModSession. Runs of the
#           two backends are different experiments and are never mixed (backend is a RESUME_KEY).
BACKENDS = ("screen", "mod")


def add_backend_args(p, default="screen"):
    p.add_argument("--backend", default=default, choices=BACKENDS,
                   help="screen = original real-time env; mod = lockstep env via the RLBridge mod "
                        "(start the game with dcmod/rebuild_and_launch.ps1 first)")
    p.add_argument("--mod-port", type=int, default=5555,
                   help="RLBridge port of the game instance to use (DC_RL_PORT), for --backend mod")


def make_session(args, **reward_cfg):
    """The env for args.backend; reward_cfg: reward, reward_lambda, reward_win_bonus."""
    if args.backend == "mod":
        from lib.mod_env import ModSession
        return ModSession(port=args.mod_port, resize_window=not args.no_resize_window, **reward_cfg)
    return GameSession(resize_window=not args.no_resize_window, game_speed=args.game_speed, **reward_cfg)

# --------------------------------------------------------------------------- enrage curriculum
# The boss (The Concierge) enrages below 30% HP. 2026-10-31, double_per_dueling seed0 at 5x, last
# 30k of 137k steps: 93% of episodes got the boss below 30%, but after that the agent was hit 6x
# as often (0.12 vs 0.02 hits per step), lived ~130 steps and took only ~3% more boss HP. That
# phase is ~19% of the experience and only comes at the end of a long fight. With
# --enrage-start-prob q, a training episode starts (with probability q) with the boss HP written
# down to --enrage-start-frac x its max, just above the threshold, so the first hits push it into
# the enraged phase. The max HP is read before the write, so the net's boss-HP input and the race
# reward stay correct. Only training uses it; eval always plays full fights. episodes.csv logs
# boss_start_frac (1.0 = full fight); learning curves and best.pt use full fights only.
FULL_FIGHT_MIN_START = 0.999


def race_reward(prev_php, new_php, prev_bhp, new_bhp, player_max, boss_max, died, won,
                lam=1.0, win_bonus=0.0):
    """One step of the "race" reward. died / won: the episode really ended this step.
    A dead player reads 1 HP (not 0) and a killed boss reads <= 1, so both count as 0.
    Returns (reward, misread): a one-step change too big to be a real hit gets 0 instead."""
    p0, b0 = prev_php / player_max, prev_bhp / boss_max
    p1 = 0.0 if died else new_php / player_max
    b1 = 0.0 if won else new_bhp / boss_max
    db, dp, misread = b0 - b1, p0 - p1, False
    if abs(db) > RACE_MAX_BOSS_STEP and not won:  # a glitched "win" is caught by is_glitch_win()
        db, misread = 0.0, True
    if abs(dp) > RACE_MAX_PLAYER_STEP and not died:
        dp, misread = 0.0, True
    r = RACE_SCALE * (db - lam * dp)
    if won:
        r += win_bonus
    return r, misread


class GameSession:
    """Thin wrapper around the original env/screen/HP code that adds timing
    and damage bookkeeping. Game logic is unchanged; the reward is lib/env.py's
    ("orig") or the HP-race reward ("race", see race_reward)."""

    def __init__(self, resize_window=True, game_speed=None, reward="race", reward_lambda=1.0,
                 reward_win_bonus=0.0):
        if reward not in REWARD_MODES:
            raise ValueError("reward must be one of %s, not %r" % (REWARD_MODES, reward))
        self.reward_mode, self.reward_lambda, self.reward_win_bonus = reward, reward_lambda, reward_win_bonus
        self.n_reward_misreads = 0
        from lib import GetScreen, Actions, env, GetHp, timing  # imported here so the self-test can mock them
        self.Actions = Actions
        self.timing = timing
        # all game-time waits (key holds, reset, recovery walk) were tuned at 2x: scale them by 2/speed
        self.time_scale = timing.set_game_speed(game_speed)
        self.n_resets, self.reset_s, self.n_reset_recoveries = 0, 0.0, 0
        self.n_walk_extended, self.walk_extra_s = 0, 0.0  # resets whose walk had to go on until the boss HP showed
        if game_speed:  # None/0 = leave the game speed alone (e.g. if you still use Cheat Engine)
            import speedhack
            speedhack.set_speed(game_speed)
            print("game speed: %.2fx (game-time waits x%.2f)" % (game_speed, self.time_scale))
        if resize_window:
            import pygetwindow
            # exact title: getWindowsWithTitle() matches substrings and can pick
            # the "...\Dead Cells\deadcells.exe" console window instead
            wins = [w for w in pygetwindow.getWindowsWithTitle("Dead Cells") if w.title.strip().lower() == "dead cells"]
            if not wins:
                raise RuntimeError("Dead Cells window not found - is the game running?")
            wins[0].size = (960, 540)
            time.sleep(0.5)
        self.screen = GetScreen.GetScreen()
        self.screen.on_lost = Actions.Nothing  # capture outage: release all keys while we wait
        self._lost_mark = getattr(self.screen, "n_lost", 0)
        keep_system_awake()
        self.env = env.env()
        self.hp = GetHp.Hp_getter()
        self.state = None
        self.player_hp = None
        self.boss_hp = None
        self.player_max_hp = None
        self.boss_max_hp = None
        self.boss_start_frac = 1.0

    def _count_walk(self):
        extra = getattr(self.env, "last_walk_extra_s", 0.0) or 0.0
        if extra > 0:
            self.n_walk_extended += 1
            self.walk_extra_s += extra

    def record_max_hp(self):
        """Call right after reset: the HP at the start of the fight is this episode's max."""
        self.player_max_hp = max(self.player_hp, 1)
        self.boss_max_hp = max(self.boss_hp, 1)
        self.boss_start_frac = 1.0

    def start_from_boss_frac(self, frac, tol=0.02, rereads=10):
        """Enrage curriculum: write the boss HP down to frac x its max (call after RunGuard's
        after_reset, so boss_max_hp is the real max). Returns True if the read-back matches.
        If the write does not take, the episode simply stays a full fight (logged as such)."""
        target = max(2, int(round(frac * self.boss_max_hp)))
        self.hp.set_boss_hp(target)
        b = None
        for _ in range(rereads):
            b = self.hp.get_boss_hp()
            if abs(b - target) <= tol * self.boss_max_hp:
                break
            time.sleep(0.05)
        else:
            print("\nWARNING: enrage start: wrote boss HP %d but it reads %s - playing a full fight" % (target, b))
            if b and 1 < b <= self.boss_max_hp:
                self.boss_hp = b
                self.boss_start_frac = b / self.boss_max_hp
            return False
        self.boss_hp = b
        self.boss_start_frac = b / self.boss_max_hp
        self.state = self.screen.grab()  # the frames should show the lowered HP bar
        return True

    @property
    def capture_interrupted(self):
        """True if screen capture was lost since the start of the current episode's reset."""
        return getattr(self.screen, "n_lost", 0) != self._lost_mark

    def reset(self, max_recover=3):
        self._lost_mark = getattr(self.screen, "n_lost", 0)
        t_reset = time.time()
        self.env._reset()
        self._count_walk()
        tries = 0
        # Not in the boss room: try again without ever walking left. The original train.py walked
        # right 8 + left 5.5, which ended left of the yellow door; walking right from there the next
        # reset entered that door, not the Concierge door (right of it) it has to enter, 2026-11-01.
        while getattr(self.env, "door_missed", False) or not self.hp.get_boss_hp():
            tries += 1
            if tries > max_recover:
                raise RuntimeError("Could not enter the boss room after %d recovery attempts" % max_recover)
            self.n_reset_recoveries += 1
            print("\nreset: not in the boss room, recovery %d/%d" % (tries, max_recover))
            if getattr(self.env, "door_missed", False):
                self.env.retry_door(step_right=tries > 1)
            else:  # the walk was done (speeds other than 3x walk even if the R was lost)
                self.env._reset()
            self._count_walk()
        self.n_resets += 1
        self.reset_s += time.time() - t_reset
        self.player_hp = self.hp.get_self_hp()
        self.boss_hp = self.hp.get_boss_hp()
        self.record_max_hp()
        self.state = self.screen.grab()

    @property
    def boss_frac(self):
        return self.boss_hp / self.boss_max_hp

    @property
    def player_frac(self):
        return self.player_hp / self.player_max_hp

    def step(self, move, action):
        prev_state, prev_php, prev_bhp = self.state, self.player_hp, self.boss_hp
        t0 = time.perf_counter()
        reward, done, new_php, new_bhp, _, _ = self.env.step(move, action, prev_php, prev_bhp)
        t1 = time.perf_counter()
        new_state = self.screen.grab()
        t2 = time.perf_counter()
        win = bool(done and new_php > 1)
        if done and not win and new_bhp <= 1:
            # once the player is dead the boss pointer chain no longer resolves (reads 0);
            # keep the last real value so boss_hp_frac_end isn't logged as "boss killed"
            new_bhp = prev_bhp
        if self.reward_mode == "race":
            reward, misread = race_reward(prev_php, new_php, prev_bhp, new_bhp, self.player_max_hp,
                                          self.boss_max_hp, died=bool(done and not win), won=win,
                                          lam=self.reward_lambda, win_bonus=self.reward_win_bonus)
            if misread:
                self.n_reward_misreads += 1
                print("\n(HP read jumped too far in one step: player %s -> %s, boss %s -> %s; reward 0 for this step)"
                      % (prev_php, new_php, prev_bhp, new_bhp))
        # if the game stores negative HP we keep the true overkill damage;
        # if it floors at 0, a fatal hit only shows the HP that was left
        damage = max(0, prev_php - new_php)
        self.state, self.player_hp, self.boss_hp = new_state, new_php, new_bhp
        return StepResult(reward, bool(done), win, prev_state, new_state, prev_php, new_php,
                          prev_bhp, new_bhp, damage, t1 - t0, t2 - t1, self.boss_max_hp,
                          self.capture_interrupted)

    def force_end_episode(self, timeout=40.0):
        """Used for truncated / glitched / quit episodes: drop the player to 2 HP and
        wait for the boss to land a hit, so the normal death->reset sequence works.
        Not 1 HP: once the player is dead the game shows 1 HP (never 0; every fatal hit in
        damage_events.csv ends at 1), so death is "HP <= 1" like in lib/env.py, and 1 HP
        would count as dead right away. Any boss hit (>= ~150 damage) kills at 2 HP."""
        self.Actions.Nothing()
        self.hp.set_self_hp(2)
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.hp.get_self_hp() <= 1:
                self.timing.gsleep(1.0)
                return True
            time.sleep(0.2)
        raise RuntimeError("force_end_episode: player did not die within %.0fs" % timeout)


# --------------------------------------------------------------------------- run guard
# Loose sanity ranges (pilot 2026-10-25: player 15482, boss 205k-247k). A value outside them
# means a pointer chain is reading the wrong thing, e.g. after a game update moved libhl.dll's base.
PLAYER_HP_RANGE = (500, 1000000)
BOSS_HP_RANGE = (10000, 10000000)


class RunGuard:
    """Stops a run early instead of logging hours of plausible-looking garbage when HP
    reading breaks. Every failure raises RuntimeError: the train/eval scripts then save
    what they have and exit with code 3, and run_experiments.py stops the queue.

    - after_reset():  HP read at the start of each episode must be in range and the
                      player's max HP must match the run's (or --expect-player-hp); a bad
                      read is re-read a few times, then `max_bad_resets` bad resets in a
                      row -> stop (an occasional bad one is tolerated and logged).
    - preflight:      after the first good reset, poll both HP values for `preflight_s`
                      with no keys pressed; they must stay inside (1, max].
    - check_episode(): `max_short_in_row` win/loss episodes in a row shorter than
                      `short_steps` (death/HP detection broken), `max_glitches` boss-HP
                      misreads or `max_capture_lost` screen-capture outages within the
                      last `glitch_window` episodes -> stop.
    """

    def __init__(self, expect_player_hp=0, preflight_s=1.0, max_bad_resets=3, short_steps=20,
                 max_short_in_row=5, glitch_window=10, max_glitches=3, max_capture_lost=3):
        self.expect_player_hp = expect_player_hp or 0
        self.ref_player = self.expect_player_hp or None
        self.preflight_s = preflight_s
        self.preflight_done = preflight_s <= 0
        self.max_bad_resets = max_bad_resets
        self.short_steps = short_steps
        self.max_short_in_row = max_short_in_row
        self.max_glitches = max_glitches
        self.max_capture_lost = max_capture_lost
        self.bad_resets = 0
        self.short_in_row = 0
        self.recent = collections.deque(maxlen=glitch_window)

    def state(self):
        return dict(ref_player=self.ref_player, bad_resets=self.bad_resets,
                    short_in_row=self.short_in_row, recent=list(self.recent))

    def load_state(self, st):
        """Continue the checks of a resumed run. The preflight runs again (the game may
        have been restarted in between)."""
        if not self.expect_player_hp:
            self.ref_player = st["ref_player"]
        self.bad_resets, self.short_in_row = st["bad_resets"], st["short_in_row"]
        self.recent.clear()
        self.recent.extend(st["recent"])

    def reset_problem(self, player_hp, boss_hp):
        if not PLAYER_HP_RANGE[0] <= player_hp <= PLAYER_HP_RANGE[1]:
            return "player HP %s outside %s" % (player_hp, PLAYER_HP_RANGE)
        if not BOSS_HP_RANGE[0] <= boss_hp <= BOSS_HP_RANGE[1]:
            return "boss HP %s outside %s" % (boss_hp, BOSS_HP_RANGE)
        if self.ref_player and abs(player_hp - self.ref_player) > 0.01 * self.ref_player:
            return ("player max HP %d, expected %d (HP edited or gear changed? every episode of every run "
                    "must start with the same HP)" % (player_hp, self.ref_player))
        return None

    def after_reset(self, session, rereads=5):
        problem = self.reset_problem(session.player_max_hp, session.boss_max_hp)
        for _ in range(rereads if problem else 0):  # a one-off misread: read again before giving up
            time.sleep(0.2)
            session.player_hp, session.boss_hp = session.hp.get_self_hp(), session.hp.get_boss_hp()
            session.player_max_hp, session.boss_max_hp = max(session.player_hp, 1), max(session.boss_hp, 1)
            problem = self.reset_problem(session.player_max_hp, session.boss_max_hp)
            if not problem:
                break
        if problem:
            self.bad_resets += 1
            print("\nWARNING: suspicious HP after reset (%d/%d): %s" % (self.bad_resets, self.max_bad_resets, problem))
            if self.bad_resets >= self.max_bad_resets:
                raise RuntimeError("HP check failed after %d resets in a row: %s. Check the pointer chains "
                                   "with probe_hp_chains.py" % (self.bad_resets, problem))
            return False
        self.bad_resets = 0
        if self.ref_player is None:
            self.ref_player = session.player_max_hp
        if not self.preflight_done:
            self.preflight(session)
        return True

    def preflight(self, session, poll_s=0.1):
        bad = []
        p = b = None
        for _ in range(max(1, int(round(self.preflight_s / poll_s)))):
            p, b = session.hp.get_self_hp(), session.hp.get_boss_hp()
            if not 1 < p <= 1.01 * session.player_max_hp:
                bad.append("player %s" % p)
            if not 1 < b <= 1.01 * session.boss_max_hp:
                bad.append("boss %s" % b)
            time.sleep(poll_s)
        if bad:
            raise RuntimeError("preflight: HP readings out of range while idle (max player %d, boss %d): %s. "
                               "Check the pointer chains with probe_hp_chains.py"
                               % (session.player_max_hp, session.boss_max_hp, ", ".join(bad[:6])))
        session.player_hp, session.boss_hp = p, b  # the boss may have hit us meanwhile
        session.state = session.screen.grab()
        self.preflight_done = True
        print("preflight OK: player HP %d / %d, boss HP %d / %d" % (p, session.player_max_hp, b, session.boss_max_hp))

    def check_episode(self, outcome, steps):
        self.recent.append(outcome)
        if outcome in ("win", "loss") and steps < self.short_steps:
            self.short_in_row += 1
        else:
            self.short_in_row = 0
        if self.short_in_row >= self.max_short_in_row:
            raise RuntimeError("%d episodes in a row ended within %d steps - death/win detection looks broken"
                               % (self.short_in_row, self.short_steps))
        n_glitch = sum(o == "glitch" for o in self.recent)
        if n_glitch >= self.max_glitches:
            raise RuntimeError("%d of the last %d episodes were glitches (boss HP misread)" % (n_glitch, len(self.recent)))
        n_lost = sum(o == "capture_lost" for o in self.recent)
        if n_lost >= self.max_capture_lost:
            raise RuntimeError("screen capture was lost in %d of the last %d episodes - keep the monitor on "
                               "and the screen unlocked" % (n_lost, len(self.recent)))


def add_guard_args(p):
    p.add_argument("--expect-player-hp", type=int, default=0,
                   help="stop if an episode starts with a different player max HP (0 = use the run's first episode)")
    p.add_argument("--preflight-s", type=float, default=1.0, help="idle HP check after the first reset (0 = off)")
    p.add_argument("--max-glitches", type=int, default=3, help="stop after this many glitches in 10 episodes")


# --------------------------------------------------------------------------- logging
EPISODE_FIELDS = (
    ["episode", "global_step", "steps", "outcome", "win", "return",
     "boss_hp_end", "boss_hp_frac_end", "player_hp_end", "player_hp_frac_end",
     "boss_hp_max", "player_hp_max", "boss_start_frac",
     "epsilon", "duration_s", "n_hits", "damage_taken",
     "mean_select_ms", "mean_env_ms", "mean_capture_ms", "mean_train_ms",
     "mean_step_ms", "p95_step_ms", "train_updates", "mean_loss_move", "mean_loss_action"]
    + ["act_" + a for a in ACTION_NAMES] + ["move_" + m for m in MOVE_NAMES]
)

DAMAGE_FIELDS = [
    "episode", "step_in_episode", "t_in_episode_s", "global_step", "damage", "fatal",
    "player_hp_before", "player_hp_after", "boss_hp_frac",
    "action", "move", "prev_actions", "defended_recent", "frames",
]

# eval step log (one row per step): what the nets believed (Q) next to what happened (reward,
# HP). Q columns are empty for the random / human agents. explore=1: the action was random (--eps).
STEP_FIELDS = (
    ["episode", "step_in_episode", "global_step", "action", "move", "explore",
     "boss_frac_in", "player_frac_in", "reward", "done", "win",
     "damage_taken", "boss_damage", "boss_hp_misread"]
    + ["q_" + a for a in ACTION_NAMES] + ["qm_" + m for m in MOVE_NAMES]
    + ["q_taken", "qm_taken", "q_gap"]
)

# eval boss-hit log: every step where the boss lost HP. The game registers a hit some steps
# after the key press, so the actions before the hit are kept too (prev_actions).
BOSS_HIT_FIELDS = [
    "episode", "step_in_episode", "t_in_episode_s", "global_step", "boss_damage", "killing_blow",
    "boss_hp_before", "boss_hp_after", "boss_hp_frac", "player_hp_frac",
    "action", "move", "prev_actions", "attacked_recent",
]


class EpisodeStats:
    def __init__(self):
        self.t_start = time.time()
        self.steps = 0
        self.ret = 0.0
        self.n_hits = 0
        self.damage = 0
        self.act_counts = [0] * N_ACTIONS
        self.move_counts = [0] * N_MOVES
        self.t = collections.defaultdict(float)
        self.step_ms = []
        self.losses_m = []
        self.losses_a = []
        self.updates = 0

    def add_step(self, move, action, reward, t_select, t_env, t_capture, t_train, train_info):
        self.steps += 1
        self.ret += reward
        self.act_counts[action] += 1
        self.move_counts[move] += 1
        self.t["select"] += t_select
        self.t["env"] += t_env
        self.t["capture"] += t_capture
        self.t["train"] += t_train
        self.step_ms.append(1000 * (t_select + t_env + t_capture + t_train))
        if train_info:
            self.updates += 1
            self.losses_m.append(train_info["loss_move"])
            self.losses_a.append(train_info["loss_action"])

    def row(self, episode, global_step, outcome, session, epsilon):
        n = max(self.steps, 1)
        r = dict(
            episode=episode, global_step=global_step, steps=self.steps, outcome=outcome,
            win=int(outcome == "win"), **{"return": round(self.ret, 4)},
            boss_hp_end=session.boss_hp, boss_hp_frac_end=round(max(session.boss_hp, 0) / session.boss_max_hp, 5),
            player_hp_end=session.player_hp,
            player_hp_frac_end=round(max(session.player_hp, 0) / session.player_max_hp, 5),
            boss_hp_max=session.boss_max_hp, player_hp_max=session.player_max_hp,
            boss_start_frac=round(getattr(session, "boss_start_frac", 1.0), 5),
            epsilon=round(epsilon, 5), duration_s=round(time.time() - self.t_start, 2),
            n_hits=self.n_hits, damage_taken=self.damage,
            mean_select_ms=round(1000 * self.t["select"] / n, 3),
            mean_env_ms=round(1000 * self.t["env"] / n, 3),
            mean_capture_ms=round(1000 * self.t["capture"] / n, 3),
            mean_train_ms=round(1000 * self.t["train"] / n, 3),
            mean_step_ms=round(float(np.mean(self.step_ms)) if self.step_ms else 0.0, 3),
            p95_step_ms=round(float(np.percentile(self.step_ms, 95)) if self.step_ms else 0.0, 3),
            train_updates=self.updates,
            mean_loss_move=round(float(np.mean(self.losses_m)), 6) if self.losses_m else "",
            mean_loss_action=round(float(np.mean(self.losses_a)), 6) if self.losses_a else "",
        )
        for i, a in enumerate(ACTION_NAMES):
            r["act_" + a] = self.act_counts[i]
        for i, m in enumerate(MOVE_NAMES):
            r["move_" + m] = self.move_counts[i]
        return r


def _to_uint8_frames(state):
    a = state.detach().float().cpu().numpy()  # (4,128,128) in [0,1]
    return np.clip(a * 255.0, 0, 255).astype(np.uint8)


def save_frame_strip(prev_state, new_state, path):
    """Save the 4 frames the agent saw before the hit and the 4 frames after,
    side by side, as one PNG (8 x 128px wide)."""
    import cv2
    before = _to_uint8_frames(prev_state)
    after = _to_uint8_frames(new_state)
    sep = np.full((before.shape[1], 6), 255, np.uint8)
    row = np.hstack(list(before) + [sep, sep] + list(after))
    cv2.imwrite(path, row)


class DamageRecorder:
    """Logs every hit the player takes: when, how much, what the agent was doing."""

    def __init__(self, run_dir, csv_name, frame_prob=0.0, history=4, prefix=""):
        self.prefix = prefix
        self.log = CsvLogger(os.path.join(run_dir, csv_name), DAMAGE_FIELDS)
        self.frame_dir = os.path.join(run_dir, "damage_frames")
        self.frame_prob = frame_prob
        self.history = history
        self.recent = collections.deque(maxlen=history)
        if frame_prob > 0:
            os.makedirs(self.frame_dir, exist_ok=True)

    def new_episode(self):
        self.recent.clear()

    def observe(self, episode, ep_stats, global_step, move, action, res, fatal):
        prev_actions = list(self.recent)
        self.recent.append(action)
        if res.damage_taken <= 0:
            return
        ep_stats.n_hits += 1
        ep_stats.damage += res.damage_taken
        frames = ""
        if self.frame_prob > 0 and (fatal or random.random() < self.frame_prob):
            frames = "%sep%05d_s%05d.png" % (self.prefix, episode, ep_stats.steps)
            save_frame_strip(res.prev_state, res.new_state, os.path.join(self.frame_dir, frames))
        window = prev_actions[-2:] + [action]  # current step + 2 before
        self.log.write(dict(
            episode=episode, step_in_episode=ep_stats.steps,
            t_in_episode_s=round(time.time() - ep_stats.t_start, 3), global_step=global_step,
            damage=res.damage_taken, fatal=int(fatal),
            player_hp_before=res.prev_player_hp, player_hp_after=res.new_player_hp,
            boss_hp_frac=round(max(res.prev_boss_hp, 0) / res.boss_max_hp, 5),
            action=ACTION_NAMES[action], move=MOVE_NAMES[move],
            prev_actions="|".join(ACTION_NAMES[a] for a in prev_actions),
            defended_recent=int(any(a in DEFENSIVE_ACTIONS for a in window)),
            frames=frames,
        ))


class StepRecorder:
    """Eval only: one row per step (Q-values, reward, HP changes) and one row per hit on the boss.
    The Q-values against the discounted return that actually followed show over-/underestimation
    (analyze_qvalues.py); the boss hits show which actions deal the damage."""

    def __init__(self, run_dir, steps_csv, boss_csv, history=4):
        self.steps = CsvLogger(os.path.join(run_dir, steps_csv), STEP_FIELDS)
        self.boss = CsvLogger(os.path.join(run_dir, boss_csv), BOSS_HIT_FIELDS)
        self.recent = collections.deque(maxlen=history)

    def new_episode(self):
        self.recent.clear()

    def observe(self, episode, ep_stats, global_step, move, action, res, boss_frac_in, player_frac_in,
                explore, q=None, glitch=False):
        """ep_stats.steps must not yet include this step (call before ep_stats.add_step).
        q = (q_action list, q_move list) from Learner.act_with_q, or None."""
        prev_actions = list(self.recent)
        self.recent.append(action)
        bdmg = max(0, res.prev_boss_hp - res.new_boss_hp)
        # same rule as race_reward: a one-step boss drop this big is an HP misread, not a hit
        misread = int(glitch or (bdmg > RACE_MAX_BOSS_STEP * res.boss_max_hp and not res.win))
        row = dict(
            episode=episode, step_in_episode=ep_stats.steps, global_step=global_step,
            action=ACTION_NAMES[action], move=MOVE_NAMES[move], explore=int(explore),
            boss_frac_in=round(boss_frac_in, 5), player_frac_in=round(player_frac_in, 5),
            reward=round(res.reward, 5), done=int(res.done), win=int(res.win and not glitch),
            damage_taken=res.damage_taken, boss_damage=0 if misread else bdmg, boss_hp_misread=misread,
        )
        if q is not None:
            qa, qm = q
            row.update({"q_" + a: round(v, 4) for a, v in zip(ACTION_NAMES, qa)})
            row.update({"qm_" + m: round(v, 4) for m, v in zip(MOVE_NAMES, qm)})
            top2 = sorted(qa, reverse=True)[:2]
            row.update(q_taken=round(qa[action], 4), qm_taken=round(qm[move], 4),
                       q_gap=round(top2[0] - top2[1], 4))
        self.steps.write(row)
        if bdmg > 0 and not misread:
            window = prev_actions[-2:] + [action]
            self.boss.write(dict(
                episode=episode, step_in_episode=ep_stats.steps,
                t_in_episode_s=round(time.time() - ep_stats.t_start, 3), global_step=global_step,
                boss_damage=bdmg, killing_blow=int(res.win),
                boss_hp_before=res.prev_boss_hp, boss_hp_after=res.new_boss_hp,
                boss_hp_frac=round(max(res.prev_boss_hp, 0) / res.boss_max_hp, 5),
                player_hp_frac=round(player_frac_in, 5),
                action=ACTION_NAMES[action], move=MOVE_NAMES[move],
                prev_actions="|".join(ACTION_NAMES[a] for a in prev_actions),
                attacked_recent=int(any(a == 0 for a in window)),
            ))

    def close(self):
        self.steps.close()
        self.boss.close()


QUIT_CMDS = ("q", "quit", "stop", "exit")
PAUSE_CMDS = ("p", "pause")
RESUME_CMDS = ("p", "r", "c", "resume", "continue", "go")
CONSOLE_HELP = "console commands (type + Enter in this window): p = pause, q = stop (saves resume.pt)"


class ConsoleCommands:
    """Commands typed into the training console, ended with Enter. Polled without blocking
    (msvcrt), so no reader thread is left blocked on stdin at exit. Only keys typed while the
    console has focus arrive here, so typing in other windows does nothing. Not a console
    (stdin redirected, not Windows): never sees a command."""

    def __init__(self):
        try:
            import msvcrt
            self.msvcrt = msvcrt
        except ImportError:
            self.msvcrt = None
        self.buf = ""
        self.drain()

    def drain(self):
        """Drop keys typed before this process started (e.g. into the queue between two runs).
        Done once at import, not at the first poll: the first poll comes only after the game
        is connected and reset, and a command typed after the help line must not be lost."""
        try:
            while self.msvcrt is not None and self.msvcrt.kbhit():
                self.msvcrt.getwch()
        except Exception:
            pass

    def poll(self):
        """The next complete line (stripped, lower case) or None."""
        m = self.msvcrt
        if m is None:
            return None
        while m.kbhit():
            ch = m.getwch()
            if ch in ("\x00", "\xe0"):          # arrow / function key: second half follows
                m.getwch()
            elif ch in ("\r", "\n"):
                line, self.buf = self.buf.strip().lower(), ""
                print()
                return line
            elif ch == "\x08":
                if self.buf:
                    self.buf = self.buf[:-1]
                    print("\b \b", end="", flush=True)
            elif ch == "\x1b":                   # Esc: clear what was typed
                self.buf = ""
            elif ch.isprintable():
                self.buf += ch
                print(ch, end="", flush=True)
        return None

    def wait_line(self):
        while True:
            line = self.poll()
            if line is not None:
                return line
            time.sleep(0.05)


_console = ConsoleCommands()


def check_pause_or_quit(global_keys=True):
    """Returns True if the user asked to quit. Typed into the console + Enter: q = quit,
    p = pause (then p / r + Enter = resume, q + Enter = quit). With global_keys (screen backend:
    the game window has the focus, so the console gets no keys) the old global hotkeys work too:
    q = quit, p = pause/resume. The mod backend leaves them off: the game does not need the focus,
    and a global q would stop the run whenever q is typed in any window."""
    cmd = _console.poll()
    if global_keys:
        import keyboard
        if keyboard.is_pressed("q"):
            return True
        if keyboard.is_pressed("p"):
            print("\npaused - press p again to resume (remember to pause the game too)")
            time.sleep(5)
            while not keyboard.is_pressed("p"):
                time.sleep(0.05)
            print("resumed")
            time.sleep(1)
            return False
    if cmd is None or cmd == "":
        return False
    if cmd in QUIT_CMDS:
        print("stop requested")
        return True
    if cmd in PAUSE_CMDS:
        print("paused - type p (or r) + Enter to resume, q + Enter to stop"
              + (" (remember to pause the game too)" if global_keys else ""))
        while True:
            cmd = _console.wait_line()
            if cmd in QUIT_CMDS:
                print("stop requested")
                return True
            if cmd in RESUME_CMDS:
                print("resumed")
                return False
            if cmd:
                print("unknown command %r - p/r = resume, q = stop" % cmd)
    print("unknown command %r - %s" % (cmd, CONSOLE_HELP))
    return False


def key_check_for(backend):
    """The check_keys callable for a backend: mod = console commands only (see check_pause_or_quit)."""
    if backend == "mod":
        return lambda: check_pause_or_quit(global_keys=False)
    return check_pause_or_quit


def episode_outcome(res, glitch, truncated):
    if res.interrupted:
        return "capture_lost"
    if glitch:
        return "glitch"
    return "truncated" if truncated else ("win" if res.win else "loss")


# --------------------------------------------------------------------------- machine / env
def keep_system_awake():
    """Stop Windows from turning the display off or sleeping while this process runs
    (either one breaks screen capture). Released automatically when the process exits.
    Does NOT stop you from locking the screen (Win+L) or switching the monitor off."""
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ES_DISPLAY_REQUIRED = 0x80000000, 0x00000001, 0x00000002
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED)
        return True
    except Exception:  # not Windows (self-test)
        return False


REQUIRED_ENV = "DQN"


def env_info():
    """Versions that can change results; stored in config.json / EVAL_DONE."""
    import platform
    import sys
    info = dict(python=platform.python_version(), python_exe=sys.executable, torch=str(torch.__version__),  # TorchVersion would break torch.load(weights_only=True)
                conda_env=os.path.basename(sys.prefix))
    try:
        from importlib.metadata import version
        info["dxcam"] = version("dxcam")
    except Exception:
        info["dxcam"] = None
    return info


def set_console_title(text):
    """Window title of the console (Windows only). Visible from the taskbar while the
    game is in front, so progress can be checked without switching windows."""
    try:
        import ctypes
        ctypes.windll.kernel32.SetConsoleTitleW(str(text))
    except Exception:  # not Windows / no console: display only, ignore
        pass


class Progress:
    """Training progress for the console (display only: nothing here is logged or affects
    training). ETA uses the speed over the last `window` steps, which include resets, so it
    follows the run getting slower/faster as episodes get longer; a gap of more than
    `pause_gap_s` between two steps (p = pause) restarts the speed estimate."""

    def __init__(self, max_steps, label="", queue_pos="", window=2000, pause_gap_s=60.0,
                 title_every_s=2.0, clock=time.time, set_title=True):
        self.max_steps, self.label, self.queue_pos = int(max_steps), label, queue_pos
        self.window, self.pause_gap_s, self.title_every_s = window, pause_gap_s, title_every_s
        self.clock, self.set_title = clock, set_title
        self.hist = collections.deque()
        self._t_title = None

    def update(self, step, episode=None):
        now = self.clock()
        if self.hist and now - self.hist[-1][0] > self.pause_gap_s:
            self.hist.clear()
        self.hist.append((now, step))
        while len(self.hist) > self.window + 1:
            self.hist.popleft()
        if self.set_title and (self._t_title is None or now - self._t_title >= self.title_every_s):
            self._t_title = now
            set_console_title(self.title(step, episode))

    def steps_per_s(self):
        if len(self.hist) < 50:  # too few steps for a stable estimate
            return None
        (t0, s0), (t1, s1) = self.hist[0], self.hist[-1]
        return (s1 - s0) / (t1 - t0) if t1 > t0 else None

    def remaining(self, step):
        return max(0, self.max_steps - step)

    def eta_s(self, step):
        r = self.steps_per_s()
        return self.remaining(step) / r if r else None

    @staticmethod
    def fmt_eta(sec):
        if sec is None:
            return "ETA ?"
        sec = int(sec)
        return "ETA %dh%02dm" % (sec // 3600, sec // 60 % 60) if sec >= 3600 else "ETA %dm" % (sec // 60)

    def tag(self):
        return "[%s]" % " ".join(x for x in (self.queue_pos, self.label) if x)

    def prefix(self, step):
        return "%s %d/%d (%.1f%%) left %d %s" % (
            self.tag(), step, self.max_steps, 100.0 * min(step, self.max_steps) / self.max_steps,
            self.remaining(step), self.fmt_eta(self.eta_s(step)))

    def title(self, step, episode=None):
        t = "%s %.1f%% %s" % (self.tag(), 100.0 * min(step, self.max_steps) / self.max_steps,
                              self.fmt_eta(self.eta_s(step)))
        return t + (" - ep %d" % episode if episode is not None else "") + " - train"


def fit_console(line):
    """Cut a \\r status line to the console width: a longer line wraps, and then every
    refresh prints a new line instead of overwriting the old one."""
    import shutil
    width = max(40, shutil.get_terminal_size((120, 30)).columns - 1)
    typed = _console.buf   # a command being typed: shown at the end, or the refresh would hide it
    if typed:
        tail = "  > " + typed[-30:]
        return line[:width - len(tail)].ljust(width - len(tail)) + tail
    return line[:width].ljust(width)


def require_dqn_env():
    """Every run must use the project's env (torch / dxcam versions): the .venv next to this
    file (made by SETUP_env.bat) or the conda env DQN (older setups). Exit if this is another
    Python (e.g. Anaconda base) unless DQN_ALLOW_ANY_ENV=1."""
    import sys
    env = os.path.basename(sys.prefix)
    venv = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".venv")
    if (env.lower() == REQUIRED_ENV.lower() or os.path.normcase(os.path.abspath(sys.prefix)) == os.path.normcase(venv)
            or os.environ.get("DQN_ALLOW_ANY_ENV") == "1"):
        return
    print("ERROR: this is Python from %s (env %r), not this project's .venv or the conda env %r.\n"
          "Use the RUN_*.bat files (they activate it; SETUP_env.bat makes .venv). "
          "Set DQN_ALLOW_ANY_ENV=1 to override." % (sys.executable, env, REQUIRED_ENV))
    sys.exit(4)


def hard_exit(code):
    """Exit without the interpreter's normal teardown. On Windows the teardown sometimes
    crashes after all data is saved (exit 0xC000041D, seen after quitting with q, most likely
    the `keyboard` hook thread being called back while Python shuts down); the queue would
    read that as a failed run. Every file is already closed when main() returns."""
    import sys
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code if isinstance(code, int) else 1)


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

# --------------------------------------------------------------------------- resume (train_ablation.py)
# A training run stopped with q, by a game error or by a crash continues from resume.pt
# instead of starting over. resume.pt holds everything the run needs to go on as if it had
# not stopped: nets, target nets, Adam state, the replay buffer with its PER priorities, the
# RNG states, the RunGuard history and the loop counters. The steps of the episode that was
# cut off stay in the replay buffer and in the step count (like a truncated episode); its
# hits are dropped from damage_events.csv, and it gets no row in episodes.csv.
RESUME_FILE = "resume.pt"
RESUME_INFO = "resume.json"  # small human-readable summary of resume.pt

# Policy snapshots every --snapshot-every env steps (snapshots/step_110k.pt): evaluating several
# late checkpoints instead of final.pt alone, so one unlucky snapshot does not decide a run's score.
SNAPSHOT_DIR = "snapshots"


def step_label(k_steps):
    """110000 -> "110k", 250 -> "250" (exact, so small test steps do not collide)."""
    return "%dk" % (k_steps // 1000) if k_steps % 1000 == 0 else "%d" % k_steps


def parse_step_label(s):
    return int(s[:-1]) * 1000 if s.endswith("k") else int(s)


def snapshot_path(run_dir, k_steps):
    return os.path.join(run_dir, SNAPSHOT_DIR, "step_%s.pt" % step_label(k_steps))


def snapshot_tag(k_steps):
    """evaluate.py --tag for a snapshot: s110k -> eval_s110k.csv, EVAL_S110K_DONE."""
    return "s" + step_label(k_steps)


def list_snapshots(run_dir):
    """[(k_steps, path)] sorted by step."""
    d = os.path.join(run_dir, SNAPSHOT_DIR)
    out = []
    if os.path.isdir(d):
        for name in os.listdir(d):
            if name.startswith("step_") and name.endswith(".pt"):
                try:
                    out.append((parse_step_label(name[5:-3]), os.path.join(d, name)))
                except ValueError:
                    pass
    return sorted(out)
# A run is only resumed if these are unchanged (display, RunGuard and device options may
# change; so may --max-steps, e.g. to extend a run).
RESUME_KEYS = ("double", "per", "dueling", "seed", "max_episode_steps", "batch_size", "gamma",
               "eps_start", "eps_end", "eps_decay", "beta_start", "beta_end", "beta_decay", "tau", "lr",
               "min_prob", "alpha", "capacity", "train_every", "best_window", "game_speed",
               "reward", "reward_lambda", "reward_win_bonus", "enrage_start_prob", "enrage_start_frac",
               "backend")


def resume_diff(old, cfg):
    """RESUME_KEYS whose value differs between a saved run config and this one. A key the
    saved config doesn't have takes its LEGACY_CONFIG value (e.g. reward "orig")."""
    return [k for k in RESUME_KEYS if old.get(k, LEGACY_CONFIG.get(k)) != cfg.get(k)]


def buffer_state(buf):
    """Replay buffer -> plain dict for torch.save. Each 4-frame state is stored once, as
    uint8 (a transition's new_state is the same tensor as the next transition's state):
    ~64 KB per state instead of 2 x 256 KB. Exact, because GetScreen makes the frames with
    ToTensor (k/255 in float32) and restore_buffer() rebuilds them the same way."""
    frames, index = [], {}

    def fid(t):
        k = id(t)
        if k not in index:
            index[k] = len(frames)
            frames.append(torch.round(t.detach().float() * 255).clamp_(0, 255).to(torch.uint8).cpu())
        return index[k]

    rows = [(fid(e.state), int(e.move), int(e.action), float(e.reward), bool(e.done), fid(e.new_state),
             float(e.boss), float(e.new_boss), float(e.player), float(e.new_player)) for e in buf.buffer]
    return dict(frames=torch.stack(frames) if frames else None, rows=rows,
                prio={h: [float(x) for x in q] for h, q in buf.prio.items()}, max_td=dict(buf.max_td))


def restore_buffer(buf, st):
    buf.buffer.clear()
    for q in buf.prio.values():
        q.clear()
    if st["frames"] is not None:
        frames = st["frames"].to(buf.device)
        cache = {}

        def get(i):
            if i not in cache:
                cache[i] = frames[i].to(torch.float32).div(255)
            return cache[i]

        for r in st["rows"]:
            buf.buffer.append(Experience(get(r[0]), r[1], r[2], r[3], r[4], get(r[5]), r[6], r[7], r[8], r[9]))
    for h, q in buf.prio.items():
        q.extend(st["prio"][h])
    buf.max_td.update(st["max_td"])


def rng_state():
    st = dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state())
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st):
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if st.get("cuda") is not None and torch.cuda.is_available() and len(st["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(st["cuda"])


def save_resume(run_dir, learner, buffer, guard, loop):
    """Write resume.pt atomically (a crash while writing keeps the previous one), then
    resume.json. Returns the seconds it took (~1 GB with a full 10k buffer)."""
    t0 = time.time()
    path = os.path.join(run_dir, RESUME_FILE)
    torch.save(dict(version=1, learner=learner.full_state(), buffer=buffer_state(buffer),
                    guard=guard.state(), rng=rng_state(), loop=loop), path + ".tmp")
    os.replace(path + ".tmp", path)
    write_json(os.path.join(run_dir, RESUME_INFO), dict(
        episode=loop["episode"], global_step=loop["global_step"], replay_buffer=len(buffer),
        stop_reason=loop.get("stop_reason"), saved=time.strftime("%Y-%m-%d %H:%M:%S")))
    return time.time() - t0


def load_resume(run_dir):
    # weights_only=False: the file also holds the Python/NumPy RNG states (our own file)
    return torch.load(os.path.join(run_dir, RESUME_FILE), map_location="cpu", weights_only=False)


def trim_episode_logs(run_dir, n_episodes, names=("episodes.csv", "damage_events.csv")):
    """Drop the rows of episodes >= n_episodes: the episode cut off by q, or episodes logged
    after the last resume.pt if the process was killed. Their hit frames are moved to
    damage_frames/_unfinished_episodes/ (a new episode reuses the same frame names).
    Returns the number of rows dropped."""
    def keep(row):
        try:
            return int(row["episode"]) < n_episodes
        except (KeyError, TypeError, ValueError):
            return False

    dropped = 0
    frame_dir = os.path.join(run_dir, "damage_frames")
    stamp = time.strftime("%Y%m%d-%H%M%S_")
    for name in names:
        path = os.path.join(run_dir, name)
        if not os.path.exists(path):
            continue
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            fields, rows = reader.fieldnames, list(reader)
        kept = [r for r in rows if keep(r)]
        if len(kept) == len(rows):
            continue
        for r in rows:
            src = os.path.join(frame_dir, r.get("frames") or "")
            if not keep(r) and r.get("frames") and os.path.isfile(src):
                dest = os.path.join(frame_dir, "_unfinished_episodes")
                os.makedirs(dest, exist_ok=True)
                target, k = os.path.join(dest, stamp + r["frames"]), 1
                while os.path.exists(target):  # never overwrite frames moved here earlier
                    target, k = os.path.join(dest, "%s%d_%s" % (stamp, k, r["frames"])), k + 1
                os.replace(src, target)
        with open(path + ".tmp", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(kept)
        os.replace(path + ".tmp", path)
        dropped += len(rows) - len(kept)
    return dropped
