"""Unified training entry point for the paper's baselines.

    python train.py --algo {random,dqn,rainbow,btr,ppo} --seed S [--config configs/<algo>.yaml]
    python train.py --algo btr --seed 0 --mock --budget 3000        # smoke test, no game needed

Every algorithm uses the same game wrapper (baselines/game_env.py), env step budget, eval
protocol and per-episode CSV (<run-dir>/episodes.csv); the shared settings are in
configs/common.yaml and an algorithm config may not override them. "rainbow" is the paper's
agent (ablation_common.Learner, Double+PER+Dueling) run under this protocol.
The original training script is train_legacy.py; train_ablation.py / evaluate.py are unchanged.

Run dir (default runs_baselines/<algo>/seed<S>): config.json, episodes.csv, tb/, resume.pt
(continue after q / a game error: re-run the same command), final.pt (or final_ppo.zip),
summary.json, DONE. Stop / pause: type q / p + Enter in this console (exit 2 on q); the
screen backend also keeps the global q / p hotkeys (the game has the focus there).
"""
import os as _os
_os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ALGOS = ("random", "dqn", "rainbow", "btr", "ppo")
SHARED_KEYS = ("budget", "env", "eval", "resume_every_episodes")
EXIT_OK, EXIT_USER_QUIT, EXIT_GAME_ERROR = 0, 2, 3


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", required=True, choices=ALGOS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--config", default=None, help="algo config (default configs/<algo>.yaml)")
    p.add_argument("--common", default=os.path.join(HERE, "configs", "common.yaml"))
    p.add_argument("--run-dir", default=None)
    p.add_argument("--runs-root", default="runs_baselines")
    p.add_argument("--mock", action="store_true", help="fake game (smoke tests)")
    # test helpers: change the shared settings for EVERY algorithm alike; never for paper runs
    p.add_argument("--budget", type=int, default=None)
    p.add_argument("--eval-every", type=int, default=None)
    p.add_argument("--eval-episodes", type=int, default=None)
    p.add_argument("--final-eval-episodes", type=int, default=None)
    p.add_argument("--stop-at-step", type=int, default=0, help="test helper: act as if q was pressed at this step")
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-resize-window", action="store_true")
    # same as ablation_common.add_backend_args (not imported here: --mock must set up its fakes first)
    p.add_argument("--backend", default="screen", choices=["screen", "mod"],
                   help="screen = original real-time env; mod = lockstep env via the RLBridge mod")
    p.add_argument("--mod-port", type=int, default=5555)
    p.add_argument("--no-tensorboard", action="store_true")
    return p


def load_config(args):
    with open(args.common) as f:
        common = yaml.safe_load(f)
    path = args.config or os.path.join(HERE, "configs", "%s.yaml" % args.algo)
    with open(path) as f:
        algo_cfg = yaml.safe_load(f) or {}
    bad = [k for k in SHARED_KEYS if k in algo_cfg]
    if bad:
        raise SystemExit("%s sets shared keys %s: they must be the same for every algorithm (configs/common.yaml)"
                         % (path, bad))
    if algo_cfg.get("algo", args.algo) != args.algo:
        raise SystemExit("%s is a config for %r, not %r" % (path, algo_cfg.get("algo"), args.algo))
    if args.budget is not None:
        common["budget"] = args.budget
    for k, v in (("every", args.eval_every), ("episodes", args.eval_episodes), ("final_episodes", args.final_eval_episodes)):
        if v is not None:
            common["eval"][k] = v
    return dict(common=common, algo=algo_cfg, algo_config_path=os.path.relpath(path, HERE))


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def prepare_run_dir(run_dir, cfg_key, fresh):
    """("done"|"new"|"resume", resume contents or None). Different settings -> old run moved aside."""
    if os.path.exists(os.path.join(run_dir, "DONE")) and not fresh:
        return "done", None
    if os.path.isdir(run_dir) and os.listdir(run_dir):
        why = "--fresh" if fresh else "unfinished run without resume.pt"
        rp = os.path.join(run_dir, "resume.pt")
        if not fresh and os.path.exists(rp):
            ck = torch.load(rp, map_location="cpu", weights_only=False)
            if ck.get("cfg_key") == cfg_key:
                return "resume", ck
            why = "settings differ from the unfinished run"
        moved = "%s_incomplete_%s" % (run_dir.rstrip("/\\"), time.strftime("%Y%m%d-%H%M%S"))
        os.rename(run_dir, moved)
        print("%s: moved it to %s, starting over" % (why, moved))
    os.makedirs(run_dir, exist_ok=True)
    return "new", None


def save_resume(run_dir, cfg_key, env, agent_state, extra=None):
    import ablation_common as C
    t0 = time.time()
    path = os.path.join(run_dir, "resume.pt")
    torch.save(dict(cfg_key=cfg_key, env=env.state_dict(), agent=agent_state, rng=C.rng_state(), extra=extra or {}),
               path + ".tmp")
    os.replace(path + ".tmp", path)
    print("saved resume.pt at step %d (%.1f s)" % (env.train_steps, time.time() - t0))


def run_off_policy(env, agent, budget, resume_every, save):
    obs, info = env.reset()
    while env.train_steps < budget:
        a = agent.act(obs, info, env.train_steps)
        obs2, r, term, trunc, info2 = env.step(a)
        if info2["valid"]:
            agent.observe(obs, info, a, r, term, trunc, obs2, info2)
        else:
            agent.cut(obs, info)  # invalid step: not stored; the previous transition's chain ends at obs
        agent.update(env.train_steps)
        obs, info = obs2, info2
        if term or trunc:
            if env.train_steps >= budget:
                break
            if resume_every and env.train_episodes % resume_every == 0:
                save()
            obs, info = env.reset()
    return obs, info


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.mock:
        from baselines import mock_game
        mock_game.install(seed=args.seed, device=args.device)
    import ablation_common as C
    from baselines.game_env import UserQuit, make_env

    cfg = load_config(args)
    common, acfg = cfg["common"], cfg["algo"]
    budget = int(common["budget"])
    run_dir = args.run_dir or os.path.join(args.runs_root, args.algo, "seed%d" % args.seed)
    key = dict(common=common, algo=acfg, seed=args.seed, mock=args.mock)
    if args.backend != "screen":   # (screen runs keep their old key, so they still resume)
        key["backend"] = args.backend
    cfg_key = json.dumps(key, sort_keys=True)
    status, ck = prepare_run_dir(run_dir, cfg_key, args.fresh)
    if status == "done":
        print(run_dir, "already DONE")
        return EXIT_OK

    # ---- seeds: python / numpy / torch (+CUDA) here; agents and the env take their own seeded RNGs
    C.seed_everything(args.seed)
    torch.backends.cudnn.benchmark = False

    info = dict(algo=args.algo, seed=args.seed, backend=args.backend, budget=budget, common=common, algo_cfg=acfg,
                algo_config_path=cfg["algo_config_path"], mock=args.mock, device=args.device,
                git_commit=git_commit(), env_info=C.env_info(),
                resumed_from_step=ck["env"]["train_steps"] if ck else None)
    C.write_json(os.path.join(run_dir, "config.json"), info)

    writer = None
    if not args.no_tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(log_dir=os.path.join(run_dir, "tb"))
        except Exception:
            writer = None
    e = common["env"]
    if args.backend == "mod" and not args.mock:
        from lib.mod_env import ModSession
        session = ModSession(port=args.mod_port, resize_window=not args.no_resize_window, reward=e["reward"],
                             reward_lambda=e["reward_lambda"], reward_win_bonus=e["reward_win_bonus"])
    else:
        session = C.GameSession(resize_window=not (args.no_resize_window or args.mock),
                                game_speed=e["game_speed"], reward=e["reward"], reward_lambda=e["reward_lambda"],
                                reward_win_bonus=e["reward_win_bonus"])
    guard = C.RunGuard(e.get("expect_player_hp", 0), e.get("preflight_s", 1.0), max_glitches=e.get("max_glitches", 3))
    check_keys = (lambda: False) if args.mock else C.key_check_for(args.backend)
    if not args.mock:
        print(C.CONSOLE_HELP)
    env = make_env(session, args.algo, args.seed, run_dir, budget, e, common["eval"], guard=guard,
                   check_keys=check_keys, writer=writer, stop_at_step=args.stop_at_step)
    resume_every = int(common.get("resume_every_episodes", 20))

    exit_code, stop_reason, model, agent = EXIT_OK, None, None, None
    t0 = time.time()
    try:
        if args.algo == "ppo":
            from baselines.ppo_sb3 import train_ppo
            zip_path = os.path.join(run_dir, "ppo_resume.zip")
            if ck:
                env.load_state_dict(ck["env"])
            elif os.path.exists(zip_path):
                os.remove(zip_path)

            def save_ppo(m):
                env.force_end_open_episode()
                m.save(zip_path)
                save_resume(run_dir, cfg_key, env, None, dict(sb3_timesteps=m.num_timesteps))
            model = train_ppo(env, acfg, args.seed, args.device, run_dir, budget,
                              resume_path=zip_path if ck else None, save_resume=save_ppo,
                              tb_dir=None if args.no_tensorboard else os.path.join(run_dir, "tb_sb3"))
        else:
            from baselines.agents import AGENTS
            agent = AGENTS[args.algo](acfg, budget, args.device, args.seed)
            if ck:
                agent.load_state_dict(ck["agent"])
                env.load_state_dict(ck["env"])
                C.set_rng_state(ck["rng"])
                print("resumed at step %d, episode %d" % (env.train_steps, env.train_episodes))
            agent.warmup()
            env.set_eval_policy(agent.greedy)
            if args.algo == "random":
                # A uniform random policy does not learn: training steps would change nothing and
                # every eval point is the same policy. Only the final eval is played (same episode
                # count, logged at eval point = budget) so the final table compares like with like.
                print("random: no training (nothing to learn), final eval only")
            else:
                run_off_policy(env, agent, budget, resume_every,
                               lambda: save_resume(run_dir, cfg_key, env, agent.state_dict()))
        stop_reason = "budget"
        env.run_eval(int(common["eval"]["final_episodes"]), budget)
    except UserQuit:
        stop_reason, exit_code = "user_quit", EXIT_USER_QUIT
    except KeyboardInterrupt:
        stop_reason, exit_code = "user_quit (Ctrl+C)", EXIT_USER_QUIT
    except RuntimeError as err:
        print("\nGAME ERROR:", err)
        stop_reason, exit_code = "game_error: %s" % err, EXIT_GAME_ERROR
    finally:
        try:
            session.Actions.Nothing()
        except Exception:
            pass

    if stop_reason != "budget" and env.train_steps < budget:
        print("\nstopping (%s): ending the episode and saving resume.pt ..." % stop_reason)
        env.force_end_open_episode()
        if agent is not None and args.algo == "random":
            # nothing worth resuming (no training): the next start moves this folder aside and
            # plays the whole eval again, so no half eval is mixed into the final one
            print("random: no resume.pt, the eval starts over next time")
        elif agent is not None:
            agent.cut(env._obs(), None)
            save_resume(run_dir, cfg_key, env, agent.state_dict())
        # PPO saved itself (save_ppo) on UserQuit; on a game error the last periodic state is lost
    if stop_reason == "budget":
        if model is not None:
            model.save(os.path.join(run_dir, "final_ppo.zip"))
        elif agent is not None and args.algo != "random":
            st = agent.state_dict()
            st.pop("buf", None)
            torch.save(st, os.path.join(run_dir, "final.pt"))
        for name in ("resume.pt", "ppo_resume.zip"):
            if os.path.exists(os.path.join(run_dir, name)):
                os.remove(os.path.join(run_dir, name))
    summary = dict(algo=args.algo, seed=args.seed, stop_reason=stop_reason, train_steps=env.train_steps,
                   train_episodes=env.train_episodes, eval_points=env.eval_round,
                   wall_time_h=round(env.wall_clock() / 3600, 3), this_process_s=round(time.time() - t0, 1),
                   resets=getattr(session, "n_resets", None))
    C.write_json(os.path.join(run_dir, "summary.json"), summary)
    if stop_reason == "budget":
        C.write_json(os.path.join(run_dir, "DONE"), summary)
    env.close()
    if writer is not None:
        writer.close()
    print("\n", summary)
    return exit_code


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)
