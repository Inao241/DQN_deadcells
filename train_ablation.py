"""Train one configuration of the ablation (one config x one seed).

Examples (run from this folder, Dead Cells open, standing in front of the boss door):
    python train_ablation.py --run-dir runs/double_per_dueling/seed0 --double 1 --per 1 --dueling 1 --seed 0
    python train_ablation.py --run-dir runs/dqn/seed1 --double 0 --per 0 --dueling 0 --seed 1

Outputs in --run-dir:
    config.json          all hyperparameters + flags
    episodes.csv         one row per episode (return, win, HP left, latency breakdown, action counts)
    damage_events.csv    one row per hit taken (damage, what the agent was doing, fatal or not)
    latest.pt / best.pt / final.pt   checkpoints
    resume.pt / resume.json          full training state to continue an unfinished run
                                     (removed when the run is DONE, unless --keep-resume)
    tb/                  TensorBoard logs
    DONE                 written only when the step budget is reached

While running: type q + Enter in this console = stop (exit code 2), p + Enter = pause/resume;
the screen backend also keeps the global q / p hotkeys (the game window has the focus there).
Quitting with q (also a game error, Ctrl+C, or the last save every --resume-every episodes
if the process was killed) saves resume.pt: re-run the same command and the run continues
where it stopped (same replay buffer, nets, optimizer and RNG state). On q the current
episode is ended first (player HP set to 1), so the game is in the usual after-death state
for the next start. --fresh starts over instead.
The status line and the console window title show the run, its position in the queue,
steps done / left and an ETA.
"""
# Anaconda numpy (MKL) and PyTorch each ship libiomp5md.dll; without this the process aborts with "OMP: Error #15"
import os as _os
_os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import os
import random
import sys
import time

import numpy as np
import torch

import ablation_common as C

EXIT_OK, EXIT_USER_QUIT, EXIT_GAME_ERROR, EXIT_NO_RESUME = 0, 2, 3, 5


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--double", type=int, default=1, choices=[0, 1])
    p.add_argument("--per", type=int, default=1, choices=[0, 1])
    p.add_argument("--dueling", type=int, default=1, choices=[0, 1])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=80000,
                   help="training budget in environment steps (same for every config); "
                        "training stops at the end of the episode in which it is reached")
    p.add_argument("--max-episode-steps", type=int, default=5000,
                   help="safety cap; an episode this long is truncated (HP reading probably broke)")
    # hyperparameters: defaults = original train.py
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--eps-start", type=float, default=0.9)
    p.add_argument("--eps-end", type=float, default=0.02)
    p.add_argument("--eps-decay", type=float, default=10000)
    p.add_argument("--beta-start", type=float, default=0.4)
    p.add_argument("--beta-end", type=float, default=1.0)
    p.add_argument("--beta-decay", type=float, default=10000)
    p.add_argument("--tau", type=float, default=0.001)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--min-prob", type=float, default=0.01)
    p.add_argument("--alpha", type=float, default=0.6)
    p.add_argument("--capacity", type=int, default=10000)
    p.add_argument("--train-every", type=int, default=4)
    p.add_argument("--reward", default="race", choices=list(C.REWARD_MODES),
                   help='"race" (default): 100 x (boss HP fraction lost - lambda x player HP fraction lost); '
                        '"orig": lib/env.py\'s reward (all runs before 2026-10-31)')
    p.add_argument("--reward-lambda", type=float, default=1.0, help="race reward: weight of player HP")
    p.add_argument("--reward-win-bonus", type=float, default=0.0, help="race reward: extra reward for a real win")
    p.add_argument("--enrage-start-prob", type=float, default=0.0,
                   help="enrage curriculum: probability that a training episode starts with the boss HP written "
                        "down to --enrage-start-frac of its max (the boss enrages below 30%%). 0 = off")
    p.add_argument("--enrage-start-frac", type=float, default=0.31, help="boss HP fraction for those episodes")
    p.add_argument("--save-every", type=int, default=10, help="episodes between latest.pt saves")
    p.add_argument("--best-window", type=int, default=20)
    p.add_argument("--snapshot-every", type=int, default=10000,
                   help="save the policy (online nets) to snapshots/step_<k>k.pt every N env steps, at the "
                        "first episode end past each multiple of N (0 = off). Steps >= --max-steps are skipped "
                        "(that one is final.pt)")
    p.add_argument("--snapshot-from", type=int, default=100000, help="first snapshot step")
    p.add_argument("--resume-every", type=int, default=20,
                   help="episodes between resume.pt saves (for a killed process; q / game errors always save). 0 = only on exit")
    p.add_argument("--fresh", action="store_true",
                   help="start over even if --run-dir has a resume.pt (the old run is moved to *_incomplete_<time>)")
    p.add_argument("--must-resume", action="store_true",
                   help="only continue from resume.pt; if that is not possible exit with code 5 and leave "
                        "--run-dir untouched instead of starting over (used by extend_runs.py)")
    p.add_argument("--keep-resume", action="store_true",
                   help="when the run is DONE, save resume.pt (~0.7 GB) instead of deleting it, so the run "
                        "can be extended later: delete DONE and re-run with a larger --max-steps")
    p.add_argument("--stop-at-step", type=int, default=0,
                   help="test helper: behave exactly as if q was pressed once this many steps are done "
                        "(0 = off). Don't pass it again when continuing the run")
    p.add_argument("--damage-frame-prob", type=float, default=0.0,
                   help="probability of saving frames for a non-fatal hit during training "
                        "(fatal hits are always saved when > 0). Evaluation saves all.")
    p.add_argument("--game-speed", type=float, default=2.0,
                   help="game speed set through speedhack.py (2.0 = what Cheat Engine was doing). "
                        "0 = don't touch the speed. The reset timings in lib/env.py assume 2x.")
    C.add_guard_args(p)
    C.add_backend_args(p)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-resize-window", action="store_true")
    # display only (console line + window title), not saved as a hyperparameter difference
    p.add_argument("--run-label", default="",
                   help='name shown in the progress line, default "<config folder> <seed folder>" from --run-dir')
    p.add_argument("--queue-pos", default="", help='position in the queue, e.g. "3/13" (run_experiments.py sets it)')
    return p


def default_label(run_dir):
    """runs/double_per/seed0 -> 'double_per seed0'"""
    parts = os.path.normpath(run_dir).split(os.sep)
    return " ".join(parts[-2:])


def prepare_run_dir(run_dir, cfg=None, fresh=False, must_resume=False):
    """Returns ("done", None), ("new", None) or ("resume", <resume.pt contents>).

    An unfinished run with a resume.pt is continued if its hyperparameters (C.RESUME_KEYS)
    match. Anything else half-finished is renamed to <name>_incomplete_<timestamp> and a
    fresh run is started, so two different attempts are never mixed in one folder."""
    if os.path.exists(os.path.join(run_dir, "DONE")):
        return "done", None
    if os.path.isdir(run_dir) and os.listdir(run_dir):
        why = "found an unfinished run without %s" % C.RESUME_FILE
        if fresh:
            why = "--fresh"
        elif os.path.exists(os.path.join(run_dir, C.RESUME_FILE)):
            try:
                ck = C.load_resume(run_dir)
            except Exception as e:  # e.g. an old or damaged file
                ck, why = None, "%s could not be read (%s)" % (C.RESUME_FILE, e)
            if ck is not None:
                old = ck["loop"]["config"]
                diff = C.resume_diff(old, cfg) if cfg is not None else []
                if not diff:
                    return "resume", ck
                why = "settings differ from the unfinished run (%s)" % ", ".join(
                    "%s %r -> %r" % (k, old.get(k, C.LEGACY_CONFIG.get(k)), cfg.get(k)) for k in diff)
        if must_resume:
            print("ERROR: --must-resume but cannot continue %s: %s. Nothing was changed." % (run_dir, why))
            return "refuse", None
        moved = "%s_incomplete_%s" % (run_dir.rstrip("/\\"), time.strftime("%Y%m%d-%H%M%S"))
        os.rename(run_dir, moved)
        print("%s: moved it to %s and starting over" % (why, moved))
    os.makedirs(run_dir, exist_ok=True)
    return "new", None


def main(argv=None, session_factory=None, check_keys=None):
    args = build_parser().parse_args(argv)
    cfg = {k.replace("-", "_"): v for k, v in vars(args).items()}
    run_dir = args.run_dir
    if args.must_resume and not os.path.exists(os.path.join(run_dir, C.RESUME_FILE)):
        print("ERROR: --must-resume but %s has no %s. Nothing was changed." % (run_dir, C.RESUME_FILE))
        return EXIT_NO_RESUME
    status, ck = prepare_run_dir(run_dir, cfg, args.fresh, args.must_resume)
    if status == "refuse":
        return EXIT_NO_RESUME
    if status == "done":
        print(run_dir, "already DONE, skipping")
        return EXIT_OK

    C.seed_everything(args.seed)
    resumes = []
    if ck:
        lp = ck["loop"]
        resumes = list(lp.get("resumes", [])) + [dict(
            episode=lp["episode"], global_step=lp["global_step"], after=lp.get("stop_reason"),
            time=time.strftime("%Y-%m-%d %H:%M:%S"))]
    cfg["env"] = C.env_info()
    cfg["resumes"] = resumes
    C.write_json(os.path.join(run_dir, "config.json"), cfg)
    device = args.device

    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(log_dir=os.path.join(run_dir, "tb"))
    except Exception:  # tensorboard not installed (or broken): everything important is in the CSVs anyway
        class _NoWriter:
            def add_scalar(self, *a, **k):
                pass

            def close(self):
                pass
        writer = _NoWriter()
        print("(tensorboard not installed - skipping TensorBoard logs, CSV logs are unaffected)")

    learner = C.Learner(cfg, device)
    buffer = C.ReplayBuffer(args.capacity, bool(args.per), args.alpha, args.min_prob, device)
    global_step, episode = 0, 0
    best_mean, recent_returns = None, []
    wall_before, guard_state, rng = 0.0, None, None
    if ck:
        learner.load_full_state(ck["learner"])
        C.restore_buffer(buffer, ck["buffer"])
        lp = ck["loop"]
        global_step, episode = lp["global_step"], lp["episode"]
        best_mean, recent_returns, wall_before = lp["best_mean"], list(lp["recent_returns"]), lp["wall_s"]
        guard_state, rng = ck["guard"], ck["rng"]
        del ck, lp  # free the CPU copy of the replay buffer
        n = C.trim_episode_logs(run_dir, episode)
        # snapshots past the resume point belong to the lost part of the run: drop them, they are
        # saved again when this trajectory gets there
        # (by the step it was saved at, not its name: step_200k can be saved after a resume point at 201k)
        for k, path in C.list_snapshots(run_dir):
            saved_at = torch.load(path, map_location="cpu", weights_only=False).get("extra", {}).get("global_step", k)
            if saved_at > global_step:
                os.remove(path)
                print("removed %s (saved at step %d, past the resume point)" % (path, saved_at))
        print("resuming: episode %d, step %d, replay buffer %d%s" % (
            episode, global_step, len(buffer), ", dropped %d log rows of the unfinished episode" % n if n else ""))
    ep_log = C.CsvLogger(os.path.join(run_dir, "episodes.csv"), C.EPISODE_FIELDS)
    dmg = C.DamageRecorder(run_dir, "damage_events.csv", frame_prob=args.damage_frame_prob, prefix="train_")
    if check_keys is None:
        check_keys = C.key_check_for(args.backend)
        print(C.CONSOLE_HELP)

    session = (session_factory or (lambda: C.make_session(
        args, reward=args.reward, reward_lambda=args.reward_lambda, reward_win_bonus=args.reward_win_bonus)))()

    exit_code, stop_reason = EXIT_OK, None
    t_run = time.time()
    print("config:", {k: cfg[k] for k in ("double", "per", "dueling", "seed", "max_steps", "game_speed", "reward", "enrage_start_prob")})
    progress = C.Progress(args.max_steps, args.run_label or default_label(run_dir), args.queue_pos)
    print("run %s: %d steps" % (progress.tag(), args.max_steps))

    guard = C.RunGuard(args.expect_player_hp, args.preflight_s, max_glitches=args.max_glitches)
    if guard_state:
        guard.load_state(guard_state)
    if rng:
        C.set_rng_state(rng)  # last: nothing above may draw random numbers after this

    def loop_state(reason):
        return dict(global_step=global_step, episode=episode, best_mean=best_mean,
                    recent_returns=list(recent_returns), wall_s=wall_before + time.time() - t_run,
                    config={k: cfg.get(k) for k in C.RESUME_KEYS}, resumes=resumes, stop_reason=reason)

    def start_episode():
        session.reset()
        ok = guard.after_reset(session)
        # draw only when the curriculum is on, so runs without it keep exactly the old random stream
        if args.enrage_start_prob > 0 and ok and random.random() < args.enrage_start_prob:
            session.start_from_boss_frac(args.enrage_start_frac)

    try:
        start_episode()
        ep = C.EpisodeStats()
        dmg.new_episode()
        while True:
            if check_keys() or (args.stop_at_step and global_step >= args.stop_at_step):
                stop_reason, exit_code = "user_quit", EXIT_USER_QUIT
                print("\nquit: ending this episode so the game is ready for the next start ...")
                try:
                    session.force_end_episode()
                except Exception as e:  # RuntimeError: the boss did not hit within 40 s
                    print("could not end the episode (%s) - let the player die / reset the game "
                          "yourself before continuing" % e)
                break

            eps = C.epsilon_at(global_step, cfg)
            t0 = time.perf_counter()
            if random.random() < eps:
                move, action = random.randint(0, C.N_MOVES - 1), random.randint(0, C.N_ACTIONS - 1)
            else:
                move, action = learner.act(session.state, session.boss_frac, session.player_frac)
            t_select = time.perf_counter() - t0

            prev_boss_frac, prev_player_frac = session.boss_frac, session.player_frac
            res = session.step(move, action)
            global_step += 1

            # A "win" in the first 3 steps, or straight from a high boss HP, means the boss
            # HP read failed (original code stopped training here). Don't learn from it.
            glitch = C.is_glitch_win(res, ep.steps)
            truncated = (not res.done) and (ep.steps + 1) >= args.max_episode_steps
            # screen capture was lost this episode: the game ran on without the agent, so
            # this transition is meaningless; end the episode (the earlier steps are fine)
            lost = res.interrupted

            if not (glitch or lost):
                buffer.append(C.Experience(
                    res.prev_state, move, action, res.reward, res.done, res.new_state,
                    prev_boss_frac, session.boss_frac, prev_player_frac, session.player_frac))

            info, t_train = None, 0.0
            if global_step % args.train_every == 0:
                t1 = time.perf_counter()
                info = learner.optimize(buffer, C.beta_at(global_step, cfg))
                t_train = time.perf_counter() - t1
                if info and learner.updates % 100 == 0:
                    for k, v in info.items():
                        writer.add_scalar("train/" + k, v, global_step)

            fatal = res.done and not res.win
            if not lost:  # damage over a capture outage is not one hit
                dmg.observe(episode, ep, global_step, move, action, res, fatal)
            ep.add_step(move, action, res.reward, t_select, res.t_env, res.t_capture, t_train, info)
            progress.update(global_step, episode)
            print(C.fit_console("%s | ep %d %s %s php %d bhp %d" % (
                progress.prefix(global_step), episode, C.MOVE_NAMES[move], C.ACTION_NAMES[action],
                session.player_hp, session.boss_hp)), end="\r")

            if not (res.done or truncated or glitch or lost):
                continue

            # ---------------- episode end
            session.Actions.Nothing()
            outcome = C.episode_outcome(res, glitch, truncated)
            ep_log.write(ep.row(episode, global_step, outcome, session, eps))
            full_fight = session.boss_start_frac >= C.FULL_FIGHT_MIN_START
            print("\nepisode %d %s return %.2f steps %d boss_hp %.1f%%%s eps %.3f buffer %d | %s" % (
                episode, outcome, ep.ret, ep.steps, 100 * session.boss_frac,
                "" if full_fight else " (enrage start %.0f%%)" % (100 * session.boss_start_frac),
                eps, len(buffer), progress.prefix(global_step)))
            tb = "episode/" if full_fight else "enrage_start/"
            writer.add_scalar(tb + "return", ep.ret, global_step)
            writer.add_scalar(tb + "win", int(res.win), global_step)
            writer.add_scalar(tb + "boss_hp_frac_end", session.boss_frac, global_step)

            # best.pt: mean return of the last full fights only (an enrage-start episode's return
            # is on another scale: it starts with ~70% of the boss already gone)
            if outcome in ("win", "loss") and full_fight:
                recent_returns.append(ep.ret)
                mean_r = float(np.mean(recent_returns[-args.best_window:]))
                if len(recent_returns) >= args.best_window and (best_mean is None or mean_r > best_mean):
                    best_mean = mean_r
                    learner.save(os.path.join(run_dir, "best.pt"),
                                 dict(episode=episode, global_step=global_step, mean_return=mean_r))
            if args.snapshot_every > 0:
                k = (global_step // args.snapshot_every) * args.snapshot_every
                sp = C.snapshot_path(run_dir, k)
                if args.snapshot_from <= k < args.max_steps and not os.path.exists(sp):
                    os.makedirs(os.path.dirname(sp), exist_ok=True)
                    learner.save_policy(sp, dict(episode=episode, global_step=global_step))
            episode += 1
            # after episode += 1: if RunGuard stops the run here, this (complete) episode stays logged
            guard.check_episode(outcome, ep.steps)
            if episode % args.save_every == 0:
                learner.save(os.path.join(run_dir, "latest.pt"), dict(episode=episode, global_step=global_step))
            if args.resume_every > 0 and episode % args.resume_every == 0 and global_step < args.max_steps:
                print("saved %s (%.1f s)" % (C.RESUME_FILE, C.save_resume(
                    run_dir, learner, buffer, guard, loop_state("periodic save"))))

            if outcome in ("glitch", "truncated") or (outcome == "capture_lost" and not res.done):
                session.force_end_episode()
            if global_step >= args.max_steps:
                stop_reason = "budget"
                break
            start_episode()
            ep = C.EpisodeStats()
            dmg.new_episode()

    except RuntimeError as e:  # game / HP reading problem: stop cleanly, keep data
        print("\nGAME ERROR:", e)
        stop_reason, exit_code = "game_error: %s" % e, EXIT_GAME_ERROR
    except KeyboardInterrupt:  # Ctrl+C in the console: same as q
        stop_reason, exit_code = "user_quit (Ctrl+C)", EXIT_USER_QUIT
    finally:
        try:
            session.Actions.Nothing()
        except Exception:
            pass
        learner.save(os.path.join(run_dir, "final.pt" if stop_reason == "budget" else "latest.pt"),
                     dict(episode=episode, global_step=global_step))
        if stop_reason != "budget" or args.keep_resume:
            try:
                dt = C.save_resume(run_dir, learner, buffer, guard, loop_state(stop_reason or "crash"))
                if stop_reason == "budget":
                    print("\nkept %s (%.1f s): to extend this run, delete DONE and re-run with a larger --max-steps"
                          % (C.RESUME_FILE, dt))
                else:
                    print("\nsaved %s (%.1f s): re-run the same command to continue from step %d (episode %d)"
                          % (C.RESUME_FILE, dt, global_step, episode))
            except Exception as e:
                print("\nWARNING: could not save %s (%s); the last periodic save is used if there is one"
                      % (C.RESUME_FILE, e))
        else:
            for name in (C.RESUME_FILE, C.RESUME_INFO):
                if os.path.exists(os.path.join(run_dir, name)):
                    os.remove(os.path.join(run_dir, name))
        ep_log.close()
        dmg.log.close()
        writer.close()

    summary = dict(stop_reason=stop_reason, episodes=episode, global_step=global_step,
                   wall_time_h=round((wall_before + time.time() - t_run) / 3600, 3), best_mean_return=best_mean,
                   resumes=len(resumes),
                   # this process only (not earlier resumed parts); recoveries > 0 = reset waits too short?
                   resets=getattr(session, "n_resets", None),
                   mean_reset_s=round(session.reset_s / session.n_resets, 2) if getattr(session, "n_resets", 0) else None,
                   reset_recoveries=getattr(session, "n_reset_recoveries", None),
                   # resets whose walk into the boss room had to go on until the boss HP showed (load was slow)
                   walk_extended=getattr(session, "n_walk_extended", None),
                   walk_extra_s=round(session.walk_extra_s, 2) if hasattr(session, "walk_extra_s") else None)
    C.write_json(os.path.join(run_dir, "summary.json"), summary)
    if stop_reason == "budget":
        C.write_json(os.path.join(run_dir, "DONE"), summary)
    print("\n", summary)
    C.set_console_title("%s %s - %s" % (progress.tag(), stop_reason, "done" if stop_reason == "budget" else "stopped"))
    return exit_code


if __name__ == "__main__":
    C.require_dqn_env()
    C.hard_exit(main())
