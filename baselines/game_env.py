"""One Gymnasium env for every algorithm, around ablation_common.GameSession (unchanged).

What is shared (and must stay identical between algorithms):
  * observation: GameSession.state, i.e. lib/GetScreen.py's 4 consecutive 128x128 grayscale
    frames (no extra frame skip / stacking), plus the two HP fractions the paper's agent
    also gets (boss HP / max, player HP / max). Exposed as
        {"frames": uint8 (4, 128, 128) = round(255 * state)  (exact: GetScreen makes k/255),
         "hp":     float32 (2,) = [boss_frac, player_frac]}
  * actions: the 3 moves x 5 actions of lib/Actions.py as ONE Discrete(15):
        joint = move * 5 + action      (move: left/right/stay, action: attack/shield/roll/jump/none)
  * reward: GameSession's reward (race reward, lambda / win bonus from the env config)
  * episode end, reset, RunGuard, glitch wins, capture loss, max-episode-steps truncation,
    enrage curriculum: the same rules as train_ablation.py
  * evaluation schedule and latency measurement (below)

Episode end flags (Gymnasium semantics):
  terminated = a real win / death
  truncated  = max episode steps, step budget reached, or an invalid episode end (a "win"
               that is really a boss-HP misread, or lost screen capture). For invalid steps
               info["valid"] is False and the reward is 0: off-policy agents don't store
               them (= train_ablation.py), PPO sees reward 0 + truncation.

Real-time / latency: like train_ablation.py the game is NOT paused; every algorithm acts
synchronously (select action -> send keys -> capture -> learn -> next step) and whatever the
learner does between two steps delays the next action. "action latency" = wall time between
the moment the observation of step t is ready (step() / reset() returned) and the moment
the agent's action for step t is sent (the next step() call): action selection + any
learning + replay bookkeeping + framework overhead, for every algorithm the same way.

Evaluation: after every `eval_every` training env steps (checked at the next training
episode boundary, so a training episode is never cut), `eval_episodes` episodes are played
with the agent's greedy policy (set_eval_policy). Eval episodes are full fights (no enrage
curriculum), are not counted in the step budget, and are logged with is_eval=1 and
eval_point = the scheduled step (k * eval_every). Eval episodes that end in a glitch or a
capture loss are logged but replayed, so each eval point has `eval_episodes` real episodes.
"""
import csv
import os
import random
import time

import numpy as np

import ablation_common as C

N_JOINT = C.N_MOVES * C.N_ACTIONS  # 15


def to_joint(move, action):
    return int(move) * C.N_ACTIONS + int(action)


def from_joint(a):
    """joint index -> (move, action)"""
    return divmod(int(a), C.N_ACTIONS)


# Required columns first (same order for every algorithm), then extras.
RESULT_FIELDS = [
    "algo", "seed", "env_step", "wall_clock", "episode_return", "episode_length",
    "boss_damage_dealt", "player_hp_lost", "win", "is_eval", "mean_action_latency",
    # extras
    "max_action_latency", "p95_action_latency", "outcome", "episode", "eval_point",
    "boss_start_frac", "boss_hp_frac_end", "player_hp_frac_end", "mean_env_ms", "mean_capture_ms",
]
# Units: env_step = training env steps (agent decisions) done so far; wall_clock = seconds since
# the run started (summed over resumed parts); boss_damage_dealt / player_hp_lost = fraction of
# that episode's max HP (boss: boss_start_frac - end fraction); latencies in milliseconds.


class UserQuit(Exception):
    """q was pressed (or --stop-at-step reached)."""


class ResultLog:
    """Append-only CSV in the shared schema, flushed every row. Knows how many rows it has
    written so a resume can drop rows logged after the last save."""

    def __init__(self, path):
        self.path = path
        new = not os.path.exists(path)
        self.n_rows = 0 if new else max(0, sum(1 for _ in open(path, newline="")) - 1)
        self.f = open(path, "a", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=RESULT_FIELDS, extrasaction="ignore")
        if new:
            self.w.writeheader()
            self.f.flush()

    def write(self, row):
        self.w.writerow(row)
        self.f.flush()
        self.n_rows += 1

    def close(self):
        self.f.close()

    @staticmethod
    def trim(path, n_rows):
        """Keep the first n_rows data rows (used when resuming)."""
        if not os.path.exists(path):
            return 0
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        if len(rows) <= n_rows:
            return 0
        with open(path + ".tmp", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=RESULT_FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows[:n_rows])
        os.replace(path + ".tmp", path)
        return len(rows) - n_rows


class _Episode:
    def __init__(self):
        self.ret, self.steps = 0.0, 0
        self.lat_ms, self.env_ms, self.cap_ms = [], [], []

    def add(self, r, lat_s, t_env, t_cap):
        self.ret += r
        self.steps += 1
        self.lat_ms.append(1000.0 * lat_s)
        self.env_ms.append(1000.0 * t_env)
        self.cap_ms.append(1000.0 * t_cap)


def _gym():
    import gymnasium as gym
    return gym


class DeadCellsEnv:
    """Gymnasium-compatible (subclassed from gymnasium.Env at construction, see make_env)."""

    metadata = {"render_modes": []}

    def __init__(self, session, algo, seed, run_dir, budget, env_cfg, eval_cfg, guard=None,
                 check_keys=None, writer=None, stop_at_step=0, clock=time.time):
        gym = _gym()
        from gymnasium import spaces
        self.session = session
        self.algo, self.seed = algo, int(seed)
        self.budget = int(budget)
        self.max_episode_steps = int(env_cfg.get("max_episode_steps", 5000))
        self.enrage_prob = float(env_cfg.get("enrage_start_prob", 0.0))
        self.enrage_frac = float(env_cfg.get("enrage_start_frac", 0.31))
        self.eval_every = int(eval_cfg.get("every", 0))
        self.eval_episodes = int(eval_cfg.get("episodes", 0))
        self.eval_at_start = bool(eval_cfg.get("at_start", True))
        self.eval_max_retries = int(eval_cfg.get("max_invalid_retries", 10))
        self.guard = guard or C.RunGuard(0, 0.0)
        self.check_keys = check_keys or (lambda: False)
        self.writer = writer
        self.stop_at_step = int(stop_at_step or 0)
        self.clock = clock
        self.log = ResultLog(os.path.join(run_dir, "episodes.csv"))
        # own RNG for the curriculum draw: the same sequence of curriculum episodes for every
        # algorithm with the same seed, whatever the agent does with the global RNGs
        self.curr_rng = random.Random(10007 * self.seed + 1)

        self.observation_space = spaces.Dict({
            "frames": spaces.Box(0, 255, (4, 128, 128), dtype=np.uint8),
            "hp": spaces.Box(0.0, 2.0, (2,), dtype=np.float32),
        })
        self.action_space = spaces.Discrete(N_JOINT)
        self.action_space.seed(self.seed)
        self.np_random = np.random.default_rng(self.seed)
        self.reward_range = (-float("inf"), float("inf"))
        self.spec = None
        self.render_mode = None

        self.train_steps = 0
        self.train_episodes = 0
        self.eval_round = 0           # eval points done
        self.next_eval = 0 if self.eval_at_start else self.eval_every
        self.wall_before = 0.0
        self.t_start = clock()
        self.eval_policy = None
        self.ep = None
        self.in_eval = False
        self.episode_open = False     # a training episode is running (needs force_end on quit)
        self._t_obs = None
        self._eval_point = None
        self.last_info = {}

    # ------------------------------------------------------------------ helpers
    def set_eval_policy(self, fn):
        """fn(obs, info) -> joint action, greedy (no epsilon / noise / sampling)."""
        self.eval_policy = fn

    def wall_clock(self):
        return self.wall_before + self.clock() - self.t_start

    def _obs(self):
        import torch
        s = self.session
        frames = torch.round(s.state.detach().float() * 255).clamp_(0, 255).to(torch.uint8).cpu().numpy()
        hp = np.array([s.boss_frac, s.player_frac], dtype=np.float32)
        return {"frames": frames, "hp": hp}

    def _info(self, **kw):
        kw["state"] = self.session.state           # the original float GPU tensor (paper agent uses it)
        kw["boss_frac"] = self.session.boss_frac
        kw["player_frac"] = self.session.player_frac
        return kw

    def _start_episode(self, train):
        s = self.session
        s.reset()
        ok = self.guard.after_reset(s)
        if train and self.enrage_prob > 0:
            draw = self.curr_rng.random()   # drawn every training episode: same stream for all algos
            if ok and draw < self.enrage_prob:
                s.start_from_boss_frac(self.enrage_frac)
        self.ep = _Episode()
        self.in_eval = not train
        self.episode_open = train
        obs = self._obs()
        self._t_obs = time.perf_counter()
        return obs

    def eval_due(self):
        return (self.eval_policy is not None and self.eval_episodes > 0 and self.eval_every > 0
                and self.train_steps >= self.next_eval and self.train_steps < self.budget)

    # ------------------------------------------------------------------ gym API
    def reset(self, seed=None, options=None):
        if self.train_steps >= self.budget and self.ep is not None:
            # budget used up (SB3's VecEnv resets right after the last step): don't start a fight
            return self._obs(), self._info(finished=True)
        if self.eval_due():
            self.run_eval(self.eval_episodes, self.next_eval)
            while self.next_eval <= self.train_steps:
                self.next_eval += self.eval_every
        obs = self._start_episode(train=True)
        self.last_info = self._info()
        return obs, self.last_info

    def step(self, a):
        lat = time.perf_counter() - self._t_obs
        if self.check_keys() or (self.stop_at_step and self.train_steps >= self.stop_at_step and not self.in_eval):
            raise UserQuit()
        s, ep = self.session, self.ep
        move, action = from_joint(a)
        res = s.step(move, action)
        train = not self.in_eval
        if train:
            self.train_steps += 1
        glitch = C.is_glitch_win(res, ep.steps)
        max_len = (not res.done) and (ep.steps + 1) >= self.max_episode_steps
        lost = bool(res.interrupted)
        budget_cut = train and self.train_steps >= self.budget and not res.done
        valid = not (glitch or lost)
        reward = float(res.reward) if valid else 0.0
        terminated = bool(res.done) and valid
        truncated = (not terminated) and (max_len or budget_cut or glitch or lost)
        ep.add(reward, lat, res.t_env, res.t_capture)
        outcome = None
        if terminated or truncated:
            s.Actions.Nothing()
            outcome = C.episode_outcome(res, glitch, max_len)
            if budget_cut and outcome not in ("glitch", "capture_lost"):
                outcome = "budget"  # cut by the step budget (not a real end, not learned as terminal)
            self._end_episode(outcome, res)
        obs = self._obs()
        self.last_info = self._info(valid=valid, outcome=outcome, move=move, action=action, glitch=glitch)
        self._t_obs = time.perf_counter()
        return obs, reward, terminated, truncated, self.last_info

    def close(self):
        try:
            self.log.close()
        except Exception:
            pass

    # ------------------------------------------------------------------ episode end
    def _end_episode(self, outcome, res):
        s, ep = self.session, self.ep
        train = not self.in_eval
        boss_end = round(max(s.boss_hp, 0) / s.boss_max_hp, 5)
        player_end = round(max(s.player_hp, 0) / s.player_max_hp, 5)
        start = round(getattr(s, "boss_start_frac", 1.0), 5)
        lat = ep.lat_ms
        row = dict(
            algo=self.algo, seed=self.seed, env_step=self.train_steps, wall_clock=round(self.wall_clock(), 2),
            episode_return=round(ep.ret, 4), episode_length=ep.steps,
            boss_damage_dealt=round(start - boss_end, 5), player_hp_lost=round(1.0 - player_end, 5),
            win=int(outcome == "win"), is_eval=int(not train),
            mean_action_latency=round(float(np.mean(lat)), 3) if lat else "",
            max_action_latency=round(float(np.max(lat)), 3) if lat else "",
            p95_action_latency=round(float(np.percentile(lat, 95)), 3) if lat else "",
            outcome=outcome, episode=self.train_episodes if train else self.eval_round,
            eval_point="" if train else self._eval_point,
            boss_start_frac=start, boss_hp_frac_end=boss_end, player_hp_frac_end=player_end,
            mean_env_ms=round(float(np.mean(ep.env_ms)), 3) if ep.env_ms else "",
            mean_capture_ms=round(float(np.mean(ep.cap_ms)), 3) if ep.cap_ms else "")
        self.log.write(row)
        if self.writer is not None and train and start >= C.FULL_FIGHT_MIN_START:
            self.writer.add_scalar("episode/return", ep.ret, self.train_steps)
            self.writer.add_scalar("episode/win", int(outcome == "win"), self.train_steps)
            self.writer.add_scalar("episode/mean_latency_ms", row["mean_action_latency"] or 0, self.train_steps)
        print("\n%s %s ep %s %s return %.2f steps %d boss_left %.3f lat mean %.1f max %.1f ms | step %d/%d" % (
            self.algo, "EVAL" if not train else "train", row["episode"], outcome, ep.ret, ep.steps, boss_end,
            row["mean_action_latency"] or 0, row["max_action_latency"] or 0, self.train_steps, self.budget))
        if train:
            self.train_episodes += 1
            self.episode_open = False
        self.guard.check_episode(outcome, ep.steps)
        if outcome in ("glitch", "truncated", "budget") or (outcome == "capture_lost" and not res.done):
            s.force_end_episode()

    def force_end_open_episode(self):
        """On quit: end the running training episode so the game is in the after-death state."""
        if self.episode_open:
            self.episode_open = False
            try:
                self.session.Actions.Nothing()
                self.session.force_end_episode()
            except Exception as e:
                print("could not end the episode (%s) - let the player die before continuing" % e)

    # ------------------------------------------------------------------ evaluation
    def run_eval(self, n_episodes, eval_point):
        """Play n_episodes valid greedy episodes (full fights). Not counted in the budget."""
        if self.eval_policy is None:
            raise RuntimeError("set_eval_policy() first")
        self._eval_point = int(eval_point)
        print("\n=== eval at %d training steps (point %d): %d episodes ===" % (self.train_steps, eval_point, n_episodes))
        done, retries = 0, 0
        results = []
        while done < n_episodes:
            obs = self._start_episode(train=False)
            info = self._info()
            while True:
                a = self.eval_policy(obs, info)
                obs, r, term, trunc, info = self.step(a)
                if term or trunc:
                    break
            if info["outcome"] in ("glitch", "capture_lost"):
                retries += 1
                if retries > self.eval_max_retries:
                    raise RuntimeError("eval: %d invalid episodes" % retries)
                continue
            done += 1
            results.append(info["outcome"] == "win")
        self.eval_round += 1
        self.in_eval = False
        if self.writer is not None:
            self.writer.add_scalar("eval/win_rate", float(np.mean(results)), eval_point)
        return results

    # ------------------------------------------------------------------ resume
    def state_dict(self):
        return dict(train_steps=self.train_steps, train_episodes=self.train_episodes, eval_round=self.eval_round,
                    next_eval=self.next_eval, wall_s=self.wall_clock(), n_rows=self.log.n_rows,
                    curr_rng=self.curr_rng.getstate(), guard=self.guard.state(),
                    np_random=self.np_random.bit_generator.state)

    def load_state_dict(self, st):
        self.train_steps, self.train_episodes = st["train_steps"], st["train_episodes"]
        self.eval_round, self.next_eval = st["eval_round"], st["next_eval"]
        self.wall_before, self.t_start = st["wall_s"], self.clock()
        self.curr_rng.setstate(st["curr_rng"])
        self.guard.load_state(st["guard"])
        self.np_random.bit_generator.state = st["np_random"]
        path = self.log.path
        self.log.close()
        n = ResultLog.trim(path, st["n_rows"])
        if n:
            print("resume: dropped %d CSV rows logged after the last save" % n)
        self.log = ResultLog(path)


def make_env(*args, **kw):
    """DeadCellsEnv as a real gymnasium.Env subclass (SB3 checks isinstance)."""
    gym = _gym()

    class _Env(DeadCellsEnv, gym.Env):
        pass

    return _Env(*args, **kw)
