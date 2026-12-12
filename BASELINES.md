# Baselines (paper comparison)

    python train.py --algo {random,dqn,rainbow,btr,ppo} --seed S [--config configs/<algo>.yaml]
    python run_baselines.py --seeds 0 1 2          # whole queue, seed-major (all algos seed 0, then seed 1, ...)
    python plot_results.py                         # -> analysis_baselines/
    python -m pytest tests -q                      # unit tests
    python train.py --algo btr --seed 0 --mock --budget 3000 --eval-every 1000 --eval-episodes 2 --final-eval-episodes 4   # smoke test, no game

`train_ablation.py`, `evaluate.py`, `ablation_common.py` and `lib/` are unchanged; the original
`train.py` is now `train_legacy.py`. Runs go to `runs_baselines/<algo>/seed<S>/`.

**Environment.** Since 2026-12-01 the paper uses the lockstep modded game, `--backend mod`
(see `dcmod/README.md`): `python run_baselines.py --seeds 0 1 2 --backend mod --runs-root runs_baselines_mod`,
or `RUN_mod.bat` for the whole queue. There the game advances only when the agent acts, so the
*Game speed* and *Real time* rows below describe only the original screen backend (`--backend screen`,
the default). Everything else in this file applies to both backends.

## What every algorithm shares

| | |
|---|---|
| Game interface | `ablation_common.GameSession`, unchanged (lib/env.py, lib/GetScreen.py, lib/GetHp.py, lib/Actions.py) |
| Observation | 4 consecutive 128x128 grayscale frames from `GetScreen.grab()` (no extra frame skip or stacking) + [boss HP fraction, player HP fraction]. Given to agents as uint8 frames (exactly `255 * state`) + float HP |
| Actions | the same 3 moves x 5 actions, as one `Discrete(15)` (`joint = move * 5 + action`) |
| Reward | race reward, lambda 0.25, win bonus 50 (paper setting). No reward clipping for any algorithm |
| Episode rules | as `train_ablation.py`: RunGuard, glitch wins and capture losses not learned from, 5000-step cap, `force_end_episode` |
| Enrage curriculum | off (paper setting since 2026-11-18): every training and eval episode is a full fight. The code still supports it (`enrage_start_prob` > 0: that share of training episodes starts at `enrage_start_frac` boss HP, drawn from an RNG seeded by `--seed`), but the earlier enr50 runs (in `runs_enr50/`) won those starts by plain attacking without it carrying over to full fights |
| Game speed | 3x |
| Budget | 180 000 training env steps (agent decisions); training stops exactly there (the cut episode is logged as `budget`). Eval steps don't count |
| Eval | greedy policy (no epsilon, noise off, PPO `deterministic=True`) for 5 episodes at step 0 and every 15 000 steps (at the next training episode end), and 20 episodes at 180 000. Glitch / capture-lost eval episodes are logged and replayed |
| Real time | the game is never paused, for any algorithm (as in `train_ablation.py`): select -> keys -> capture -> learn -> next step, all synchronous. Every agent does a dry-run warmup (real forward/backward/optimizer step on dummy data, then all weights, optimizer state and RNGs restored) before the first episode, so CUDA init doesn't show as a stall in the game |
| Latency | per step: wall time from "observation ready" to "action sent" (selection + learning + bookkeeping). Logged per episode: mean, p95, max |
| Seeds | `--seed` seeds python `random`, NumPy, torch (+CUDA), the agent's own RNG, the action space, SB3 and the curriculum RNG (unused while the curriculum is off). The game itself is not deterministic |

`episodes.csv` (one row per episode, train and eval): `algo, seed, env_step, wall_clock, episode_return,
episode_length, boss_damage_dealt, player_hp_lost, win, is_eval, mean_action_latency`, then extras
`max_action_latency, p95_action_latency, outcome, episode, eval_point, boss_start_frac, boss_hp_frac_end,
player_hp_frac_end, mean_env_ms, mean_capture_ms`. Damage columns are fractions of the episode's max HP,
latencies in ms, wall_clock in seconds (summed over resumed parts). TensorBoard: `<run>/tb` (+ `tb_sb3` for PPO).

## Hyperparameters (for the appendix)

Notation: B = budget = 180 000 env steps (150 000 until 2026-11-28, aligned with the ablation runs). "x B" = given as a fraction of the budget.

### Random
Uniform over the 15 joint actions. No parameters. It does not learn, so it is not trained: `train.py --algo random`
plays only the final eval (20 full-fight episodes per seed, logged at eval point B) and `plot_results.py` draws it as a
flat dashed reference line over the whole training axis. A quit during that eval saves no `resume.pt`; the next start
plays the whole eval again.

### DQN (Mnih et al. 2015)

| Hyperparameter | Value | Nature |
|---|---|---|
| Network | conv 32x8 s4, 64x4 s2, 64x3 s1, FC 512 (+2 HP inputs), linear 15 | same (84x84 input) |
| Loss | Huber (delta 1) | error clipping to [-1, 1] |
| Optimizer | RMSProp (centered), lr 2.5e-4, alpha 0.95, eps 0.01 | same |
| Batch size | 32 | 32 |
| Discount | 0.99 | 0.99 |
| Update frequency | 1 gradient step / 4 env steps | 4 |
| Target update | hard copy every 10 000 env steps | C = 10 000 |
| Replay | uniform, 30 000 transitions | 1 000 000 |
| Replay start | 0.001 x B = 180 steps | 50 000 of 50M frames |
| Exploration | epsilon 1.0 -> 0.1 linear over 0.02 x B = 3 600 steps | 1M of 50M frames |
| Reward clipping | none | [-1, 1] |

### Paper agent ("rainbow" in train.py)

`ablation_common.Learner` unchanged: two factored heads (action, then move conditioned on the action),
Double DQN, PER, dueling, Adam(amsgrad) lr 1e-4, batch 64, gamma 0.99, soft target tau 0.001,
epsilon 0.9 -> 0.02 (exp decay 10 000), PER alpha 0.6 / beta 0.4 -> 1 over 10 000 / min prob 0.01,
capacity 30 000, 1 update / 2 env steps, grad value clip 5, Huber loss. **It is not full Rainbow**:
no distributional head, noisy nets or n-step returns.

### PPO (Stable-Baselines3 2.7.1, rl-baselines3-zoo `atari`)

| Hyperparameter | Value used | zoo / SB3 |
|---|---|---|
| Policy | MultiInputPolicy = NatureCNN (512) on frames + HP concat, linear pi / vf heads, shared extractor, orthogonal init | CnnPolicy (same network, image only) |
| n_envs | 1 | 8 |
| n_steps | 128 (rollout = 128 transitions) | 128 (x8 = 1024) |
| batch_size | 256 set -> 128 used (one minibatch per epoch, SB3 warns) | 256 |
| n_epochs | 4 | 4 |
| learning rate | 2.5e-4 linear to 0 | lin_2.5e-4 |
| clip range | 0.1 linear to 0 | lin_0.1 |
| vf_coef / ent_coef | 0.5 / 0.01 | same |
| gamma / GAE lambda | 0.99 / 0.95 | SB3 defaults |
| max_grad_norm | 0.5 | SB3 default |
| Adam eps | 1e-5 | SB3 default |
| Advantage normalisation | on | SB3 default |
| Reward clipping / frame stack wrapper | none / none (frames already 4-stacked by the env) | AtariWrapper clips, VecFrameStack 4 |

The exact values SB3 used are written to `<run>/ppo_effective_hparams.json`.

#### PPO (tuned): `configs/ppo_tuned.yaml`, run as `run_baselines.py --algos ppo_tuned`

The zoo `atari` entry is made for 8 envs and 10M frames. With 1 env and 180k steps it did only ~5.6k gradient
steps (one 128-sample minibatch x 4 epochs per 128 steps), its linear annealing froze the policy for the last
third of the budget (approx_kl ~1e-4 after 120k steps), and its entropy fell from 2.7 to ~0.7 within 15-45k
steps. No run won a fight (runs_baselines_mod/ppo). The tuned variant takes SB3's own defaults, which are made
for few envs, and keeps ent_coef 0.01. With SB3's lr 3e-4 the first try's approx_kl grew every update (0.02 to
0.105 within 16k steps, clip fraction 0.62) while the play stayed at random level, so lr is 1e-4 (KL scales about
with lr^2) and target_kl 0.03 stops an update's epochs if KL still runs away. There was no hyperparameter search.
The network and everything else are unchanged. Run dir: `<runs-root>/ppo_tuned/seed<S>`.

| Hyperparameter | PPO (tuned) | PPO (zoo atari) |
|---|---|---|
| n_steps (rollout) | 2048 | 128 |
| batch_size | 64 (32 minibatches) | 256 set -> 128 used (1 minibatch) |
| n_epochs | 10 | 4 |
| learning rate | 1e-4 constant | 2.5e-4 linear to 0 |
| target_kl | 0.03 (epochs stop at approx_kl > 0.045) | none |
| clip range | 0.2 constant | 0.1 linear to 0 |
| ent_coef | 0.01 (SB3 default 0) | 0.01 |
| gradient steps in 180k env steps | up to ~28k (batch 64; fewer if target_kl stops epochs) | ~5.6k (batch 128) |
| rest | as PPO above | |

### BTR (Clark et al., ICML 2025; github.com/VIPTankz/BTR)

| Hyperparameter | Value used | BTR (repo main.py / Agent.py = paper Table D6) |
|---|---|---|
| Encoder | IMPALA x2 (16, 32, 32 -> 32, 64, 64 ch), spectral norm on residual convs, adaptive max-pool 6x6 | same |
| Head | IQN, 8 taus, 64 cos embeddings; dueling, noisy (factorised, sigma 0.5) 512-unit layers | same |
| Munchausen | tau 0.03, alpha 0.9, clip l0 = -1 | same |
| n-step / discount | 3 / 0.997 | same |
| Loss | quantile Huber, kappa 1 | same |
| Optimizer | Adam, lr 5e-5, eps 0.005 / 16 = 3.1e-4 | vectorised: lr 1e-4, eps 0.005 / 256; repo's `--vector 0` preset: lr 5e-5, batch 16 |
| Batch size | 16 | 256 (vector 0: 16) |
| Gradient steps | 1 per 4 env steps | 1 per vector step of 64 envs (vector 0: 1 per step of 4 envs) |
| Grad clip | norm 10 | 10 |
| Target network | hard copy every 500 gradient steps (= 2 000 env steps) | 500 gradient steps |
| Replay | PER alpha 0.2, IS exponent 0.2, 30 000 transitions | alpha 0.2, IS exponent = alpha (as in the repo's PER.sample), 2^20 |
| Replay start | 0.004 x B = 720 steps | 200k of 50M steps |
| Epsilon | 1.0 -> 0.01 with BTR's rule eps -= (eps - 0.01) / (0.04 x B = 7 200) per step; off after 0.5 x B | 2M steps; off after 50 % (100M of 200M frames) |
| Eval | greedy, noise off, epsilon 0 | epsilon 0.01 before 125M frames, then 0 |
| Envs | 1 | 64 |
| Reward clipping | none | [-1, 1] |

## Differences from the original methods, and why

* **All:** no reward clipping (DQN, PPO's AtariWrapper and BTR all clip to [-1, 1]). The reward is
  part of the shared environment, and clipping would erase the win bonus (50) the paper's agent
  is trained with. 128x128 input instead of 84x84 (the shared preprocessing); the 2 HP fractions
  are an extra input (the paper's agent gets them too).
* **All:** replay capacity 30 000 for DQN / BTR (the paper agent's value, chosen for GPU memory; the
  new buffers keep uint8 frames on the CPU and could hold more).
* **DQN / BTR schedules** (replay start, epsilon decay, BTR's epsilon switch-off) are the same
  *fraction* of the training budget as in the original papers: their absolute values (millions of
  steps) are longer than our whole budget. Per-update quantities (lr, batch, target period,
  update frequency) are the originals. *Uncertain:* other conventions exist (SB3 zoo DQN: epsilon
  over 10 % of training, target every 1 000 steps). Nature's C = 10 000 is read as env steps
  (Algorithm 1); its table describes it in parameter updates (= 40 000 env steps).
* **BTR, single environment:** the repo's own non-vectorised preset (`--vector 0`: lr 5e-5, batch 16,
  1 gradient step per 4 env steps) is used, so the samples-per-transition ratio (4) is BTR's.
  The repo's preset still runs 4 envs; here there is 1. Target updates stay at 500 gradient steps
  (as the repo does in that preset).
* **BTR, ported faithfully even where it looks odd:** the Munchausen log-policy term uses the
  *online* network (`self.net.qvals(states)`; the M-DQN paper uses the target net); PER
  importance weights use alpha (0.2) as exponent, not beta (the repo's comment calls it an
  accident that worked better); online-net noise is resampled at action selection, target-net
  noise at each learn call. IQN action values average 8 random taus, so the greedy policy is
  still slightly stochastic.
* **BTR n-step:** a chain cut by truncation bootstraps with gamma^k for the k steps actually
  summed (the repo always uses gamma^n). Only affects truncated / cut episodes (rare).
* **PPO:** n_envs = 1, so each update sees 128 transitions instead of 1024 and the 256 minibatch
  becomes one 128 minibatch. MultiInputPolicy instead of CnnPolicy because of the HP input; the
  network is CnnPolicy's. A PPO update (~25 ms, every 128 steps) happens between two game steps
  and shows in `max_action_latency`.
* **Resume:** off-policy runs resume exactly (nets, optimizer, replay, RNGs). PPO resumes from the
  SB3 zip; the partial rollout at the quit is lost and SB3's RNG state is not restored.

## Files

| File | |
|---|---|
| `train.py` | unified entry point, off-policy loop, resume, final eval, DONE |
| `run_baselines.py` | seed-major queue |
| `plot_results.py` | eval curves (mean ± 95 % t-CI over seeds), `results.md/.tex`, `latency.md`, `curves.csv` |
| `baselines/game_env.py` | shared Gymnasium env, eval scheduler, latency, CSV schema |
| `baselines/agents.py` | random, DQN, paper-agent adapter, BTR (+ loss functions) |
| `baselines/networks.py` | Nature CNN, BTR's IMPALA-IQN (ported) |
| `baselines/replay.py` | n-step uniform / prioritized replay with sum tree |
| `baselines/ppo_sb3.py` | SB3 PPO setup, warmup, effective-hyperparameter dump |
| `baselines/mock_game.py` | fake game for smoke tests |
| `configs/*.yaml` | `common.yaml` (shared, enforced) + one per algorithm |
| `tests/test_baselines.py` | n-step, PER, IQN / quantile loss, Munchausen target, DQN target |
