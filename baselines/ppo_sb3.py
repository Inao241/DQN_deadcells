"""PPO baseline: Stable-Baselines3 PPO on the shared DeadCellsEnv, n_envs = 1.

Hyperparameters: rl-baselines3-zoo hyperparams/ppo.yml, "atari" entry (n_steps 128,
n_epochs 4, batch_size 256, lr lin_2.5e-4, clip lin_0.1, vf 0.5, ent 0.01; the rest SB3
defaults: gamma 0.99, gae_lambda 0.95, max_grad_norm 0.5, ...), not tuned. The values SB3
actually uses are read back from the model and written to <run>/ppo_effective_hparams.json.

Policy: the observation is a Dict (frames + 2 HP fractions, the same input every algorithm
gets), which CnnPolicy cannot take; MultiInputPolicy is used with exactly CnnPolicy's
network: NatureCNN (512 features) on the frames, the HP fractions concatenated, then linear
policy / value heads (net_arch=[] like CnnPolicy), shared extractor, orthogonal init.
"""
import json
import os

from baselines.game_env import UserQuit


def linear_schedule(v0):
    def f(progress_remaining):
        return progress_remaining * v0
    f.initial_value = v0
    return f


def build_ppo(env, cfg, seed, device, tb_dir=None):
    from stable_baselines3 import PPO
    p = dict(cfg["ppo"])
    lr, clip = p.pop("learning_rate"), p.pop("clip_range")
    lr = linear_schedule(float(lr[4:])) if isinstance(lr, str) and lr.startswith("lin_") else float(lr)
    clip = linear_schedule(float(clip[4:])) if isinstance(clip, str) and clip.startswith("lin_") else float(clip)
    pk = cfg.get("policy_kwargs", {})
    policy_kwargs = dict(features_extractor_kwargs=dict(cnn_output_dim=int(pk.get("cnn_output_dim", 512))),
                         net_arch=dict(pi=list(pk.get("pi", [])), vf=list(pk.get("vf", []))),
                         share_features_extractor=bool(pk.get("share_features_extractor", True)))
    return PPO("MultiInputPolicy", env, learning_rate=lr, clip_range=clip, seed=seed, device=device,
               policy_kwargs=policy_kwargs, tensorboard_log=tb_dir, verbose=0, **p)


def effective_hparams(model):
    keys = ["n_steps", "batch_size", "n_epochs", "gamma", "gae_lambda", "ent_coef", "vf_coef", "max_grad_norm",
            "normalize_advantage", "use_sde", "target_kl", "n_envs"]
    out = {k: getattr(model, k, None) for k in keys}
    out["learning_rate_at_start"] = float(model.lr_schedule(1.0))
    out["learning_rate_at_end"] = float(model.lr_schedule(0.0))
    out["clip_range_at_start"] = float(model.clip_range(1.0))
    out["clip_range_at_end"] = float(model.clip_range(0.0))
    out["clip_range_vf"] = None if model.clip_range_vf is None else float(model.clip_range_vf(1.0))
    out["rollout_buffer_size"] = model.n_steps * model.n_envs
    out["effective_minibatch"] = min(model.batch_size, model.n_steps * model.n_envs)
    out["minibatches_per_epoch"] = -(-model.n_steps * model.n_envs // model.batch_size)
    out["optimizer"] = type(model.policy.optimizer).__name__
    out["optimizer_eps"] = model.policy.optimizer.defaults.get("eps")
    out["policy"] = type(model.policy).__name__
    out["features_extractor"] = type(model.policy.features_extractor).__name__
    out["ortho_init"] = model.policy.ortho_init
    out["n_parameters"] = sum(p.numel() for p in model.policy.parameters())
    return out


def warmup_ppo(model):
    """Same dry run as the off-policy agents (baselines.agents.dry_run): a rollout-style forward
    and one PPO-style gradient step on dummy data, then policy, optimizer and RNGs restored."""
    import numpy as np
    import torch
    from stable_baselines3.common.utils import obs_as_tensor
    from baselines.agents import dry_run
    pol = model.policy
    n = model.n_steps * model.n_envs
    one = {"frames": np.zeros((1, 4, 128, 128), np.uint8), "hp": np.zeros((1, 2), np.float32)}
    many = {k: np.repeat(v, min(n, model.batch_size), 0) for k, v in one.items()}

    def fn():
        pol.set_training_mode(False)
        with torch.no_grad():
            pol(obs_as_tensor(one, model.device))
            model.predict({k: v[0] for k, v in one.items()}, deterministic=True)
        pol.set_training_mode(True)
        obs = obs_as_tensor(many, model.device)
        acts = torch.zeros(len(many["hp"]), dtype=torch.long, device=model.device)
        values, log_prob, entropy = pol.evaluate_actions(obs, acts)
        loss = values.sum() + log_prob.sum() + entropy.sum()
        pol.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pol.parameters(), model.max_grad_norm)
        pol.optimizer.step()
        pol.set_training_mode(False)
    dry_run(dict(policy=pol, opt=pol.optimizer), fn)


def train_ppo(env, cfg, seed, device, run_dir, budget, resume_path=None, save_resume=None, tb_dir=None):
    """Returns the model. Stops exactly when env.train_steps reaches the budget. Raises
    UserQuit like the off-policy loop (the caller saves)."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback

    if resume_path and os.path.exists(resume_path):
        model = PPO.load(resume_path, env=env, device=device)
        print("resumed PPO model at %d SB3 timesteps" % model.num_timesteps)
    else:
        model = None
    if model is None:
        model = build_ppo(env, cfg, seed, device, tb_dir)
    warmup_ppo(model)  # also after a resume: the CUDA context is new
    with open(os.path.join(run_dir, "ppo_effective_hparams.json"), "w") as f:
        json.dump(effective_hparams(model), f, indent=2, default=str)

    env.set_eval_policy(lambda obs, info: int(model.predict(obs, deterministic=True)[0]))

    class Budget(BaseCallback):
        def _on_step(self):
            return env.train_steps < budget

    remaining = max(1, budget - env.train_steps)
    try:
        model.learn(total_timesteps=remaining, callback=Budget(), reset_num_timesteps=resume_path is None
                    or not os.path.exists(resume_path), progress_bar=False)
    except UserQuit:
        if save_resume:
            save_resume(model)
        raise
    return model
