"""Baselines for the paper (random / DQN / Rainbow-style paper agent / BTR / PPO).

Every algorithm runs on the SAME game wrapper (baselines.game_env.DeadCellsEnv), which uses
ablation_common.GameSession unchanged: same observation preprocessing (lib/GetScreen.py),
same reward (race reward, paper settings), same action set (3 moves x 5 actions), same
episode end / reset / RunGuard logic as train_ablation.py. Entry point: train.py --algo ...
"""
