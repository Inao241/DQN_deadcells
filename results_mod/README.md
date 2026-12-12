# Ablation results (runs_mod)

Setting (from the runs' config.json): Environment: lockstep modded Dead Cells (RLBridge mod, `--backend mod`): the game only advances when the agent acts, 12 game frames per agent step with the same key timing and observation as the real-time env, so game speed and compute time do not affect the fight. Budget: 180k env steps per run (an episode ends after at most 5000 steps). Reward: race reward (lambda 0.25, win bonus 50). No enrage curriculum (every episode is a full fight). Learner: batch 64, gamma 0.99, Adam lr 0.0001, soft target update tau 0.001, replay capacity 30000, one update every 2 env steps; epsilon 0.9 -> 0.02 (exponential, 10000-step scale). PER (configs with PER): alpha 0.6, beta 0.4 -> 1 (10000-step scale), priority floor 0.01. Checkpoints: policy snapshots every 10k steps from 150k; best.pt = best 20-episode mean training return. Only finished seeds.

**Primary score: training win rate over the last 50k steps** (episodes after 130k steps; epsilon 0.02 there, 95-129 full fights per seed). It averages the late policy instead of one checkpoint, and every run has it. Eval scores: 20 greedy fights per checkpoint (final.pt, best.pt); multi-checkpoint = mean over the evaluated policy snapshots (10 fights each; the 150k one of a run continued from 150k reuses its 20-fight final.pt eval) and final.pt, only for runs with snapshots.

Over seeds: IQM (interquartile mean; equals the mean for n <= 3) with a 95% stratified bootstrap CI (Agarwal et al. 2021). With 2-4 seeds the CIs are optimistic; read them as descriptive.

| Config | Seeds | Late training (primary) | final.pt eval | best.pt eval | Multi-ckpt eval |
|---|---|---|---|---|---|
| Random | 1 | – | 0 | – | – |
| DQN | 4 | 61 [54, 82] | 75 [70, 80] | 72 [40, 90] | 72 [56, 80] |
| DQN+PER | 4 | 70 [36, 98] | 92 [50, 100] | 88 [55, 100] | 81 [55, 100] |
| Double | 4 | 50 [37, 86] | 75 [25, 100] | 90 [40, 95] | 68 [36, 98] |
| Double+PER | 4 | 73 [44, 87] | 92 [85, 95] | 98 [90, 100] | 87 [71, 94] |
| Double+PER+Dueling | 4 | 58 [16, 94] | 82 [20, 100] | 78 [55, 100] | 76 [32, 90] |

Per seed (win rate %):

| Config | Late training | final.pt | best.pt | Multi-ckpt |
|---|---|---|---|---|
| DQN | s0 62, s1 60, s2 82, s3 54 | s0 70, s1 75, s2 80, s3 75 | s0 55, s1 90, s2 90, s3 40 | s0 75, s1 56, s2 80, s3 69 |
| DQN+PER | s0 87, s1 36, s2 98, s3 54 | s0 100, s1 50, s2 100, s3 85 | s0 95, s1 55, s2 100, s3 80 | s0 95, s1 55, s2 100, s3 66 |
| Double | s0 86, s1 60, s2 39, s3 37 | s0 90, s1 100, s2 60, s3 25 | s0 95, s1 95, s2 85, s3 40 | s0 98, s1 82, s2 52, s3 36 |
| Double+PER | s0 85, s1 44, s2 60, s3 87 | s0 90, s1 85, s2 95, s3 95 | s0 90, s1 95, s2 100, s3 100 | s0 85, s1 71, s2 89, s3 94 |
| Double+PER+Dueling | s0 77, s1 38, s2 94, s3 16 | s0 95, s1 70, s2 100, s3 20 | s0 90, s1 65, s2 100, s3 55 | s0 89, s1 62, s2 90, s3 32 |

## Baselines (runs_baselines_mod)

Same environment, reward and 180k-step budget, trained by `train.py` with each algorithm's own hyperparameters (BASELINES.md). Primary score as above (training episodes after 130k steps). Final eval: the greedy eval at the budget (20 fights per seed), the counterpart of final.pt. Note: DQN (Mnih et al. 2015) keeps epsilon 0.1 in training, so its training win rate is lower than its greedy eval; Rainbow has the hyperparameters of the ablation's Double+PER+Dueling.

| Algorithm | Seeds | Late training (primary) | Final eval | Per seed: late training | Per seed: final eval |
|---|---|---|---|---|---|
| DQN (Mnih et al. 2015) | 3 | 1 [0, 2] | 17 [0, 50] | s0 0, s1 0, s2 2 | s0 50, s1 0, s2 0 |
| PPO | 3 | 0 [0, 0] | 0 [0, 0] | s0 0, s1 0, s2 0 | s0 0, s1 0, s2 0 |
| Rainbow | 3 | 45 [28, 54] | 58 [10, 90] | s0 28, s1 53, s2 54 | s0 10, s1 90, s2 75 |
| BTR | 3 | 88 [70, 98] | 95 [90, 100] | s0 95, s1 98, s2 70 | s0 95, s1 100, s2 90 |

![baselines vs ablation](combined.png)

## Probability of improvement (primary score)

P(X > Y): chance that a random seed of X has a higher score than a random seed of Y (ties 1/2), 95% bootstrap CI. 0.5 = no difference; a CI that contains 0.5 means the seeds cannot tell them apart.

| X | Y | Seeds | P(X > Y) | 95% CI |
|---|---|---|---|---|
| Double | DQN | 4 vs 4 | 0.38 | [0.00, 0.81] |
| Double+PER | Double | 4 vs 4 | 0.69 | [0.25, 1.00] |
| Double+PER+Dueling | Double+PER | 4 vs 4 | 0.38 | [0.00, 0.81] |
| Double+PER+Dueling | DQN | 4 vs 4 | 0.44 | [0.00, 0.94] |
| DQN+PER | DQN | 4 vs 4 | 0.50 | [0.00, 1.00] |
| Double+PER | DQN+PER | 4 vs 4 | 0.50 | [0.00, 1.00] |

## Double x PER (2x2, primary score)

DQN, DQN+PER, Double and Double+PER form a 2x2 design. A main effect is the mean of its two simple effects (one per level of the other factor), in percentage points of the late training win rate; P(improvement) is the mean of the two within-level P(X > Y). Each main effect therefore uses every seed of the four cells. 95% CIs: stratified bootstrap.

| | PER off | PER on |
|---|---|---|
| Double off | DQN 64 (n=4) | DQN+PER 68 (n=4) |
| Double on | Double 56 (n=4) | Double+PER 69 (n=4) |

Cell values: mean over seeds (win rate %).

| Effect | Δ win rate (pp) | 95% CI | P(improvement) | 95% CI |
|---|---|---|---|---|
| Double (main effect) | -3.9 | [-22.5, +14.9] | 0.44 | [0.12, 0.75] |
| PER (main effect) | +8.8 | [-10.2, +27.4] | 0.59 | [0.25, 0.88] |
| Double x PER interaction | +9.5 | [-27.1, +46.4] | – | – |

## Figures

![summary](summary.png)

![probability of improvement](improvement.png)

![eval boss hp](eval_boss_hp.png)

![training curves](train_curves.png)

![double x per](factorial.png)

Per-seed scores: [scores.csv](scores.csv), [baseline_scores.csv](baseline_scores.csv). Regenerate: `python plot_paper.py --root runs_mod --random runs_mod/random/seed0/eval.csv --baselines runs_baselines_mod --out results_mod`
