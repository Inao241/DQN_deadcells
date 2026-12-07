"""Evaluate a trained run (or a random agent) with exploration off.

    python evaluate.py --run-dir runs/double_per_dueling/seed0 --episodes 20
    python evaluate.py --random --run-dir runs/random/seed0 --episodes 20 --seed 0
    python evaluate.py --human --run-dir runs/human/me --episodes 20   # you play, script only records

Writes into --run-dir:
    eval.csv                 one row per evaluation episode
    eval_damage_events.csv   every hit taken during evaluation
    eval_steps.csv           every step: Q-values of the nets, reward, HP changes (analyze_qvalues.py)
    eval_boss_hits.csv       every hit on the boss: damage, the agent's action and the ones before
    damage_frames/eval_*.png frames before/after every hit (for the damage analysis)
    EVAL_DONE
    eval_meta.json           settings of this eval (a resumed eval must use the same ones)
With --tag X every name gets the tag (eval_X.csv, eval_X_damage_events.csv, eval_X_steps.csv, eval_X_meta.json,
EVAL_X_DONE, damage_frames/eval_X_*.png), so a second eval of the same run, e.g.
    python evaluate.py --run-dir runs_long/double_per/seed1 --checkpoint best.pt --tag best
is kept next to the default one and never touches eval.csv.

An unfinished eval (quit with q, game error, crash) is resumed: re-run the same command and
it continues from the episodes already in eval.csv. Episodes are independent (fixed policy),
so a resumed eval is the same experiment. A finished eval (EVAL_DONE), --fresh, or different
settings start over; the old files are kept as *.old_<time> (frames in
damage_frames/eval_old_<time>/).
"""
# Anaconda numpy (MKL) and PyTorch each ship libiomp5md.dll; without this the process aborts with "OMP: Error #15"
import os as _os
_os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import csv
import json
import os
import random
import sys
import time

import torch

import ablation_common as C


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--checkpoint", default="final.pt", help="final.pt (default, unbiased) / best.pt / latest.pt")
    p.add_argument("--tag", default="", help='name of this eval, e.g. "best" -> eval_best.csv, EVAL_BEST_DONE '
                   '(default "": eval.csv, EVAL_DONE). Use one tag per checkpoint')
    p.add_argument("--eps", type=float, default=0.0, help="exploration during eval (0 = greedy)")
    p.add_argument("--random", action="store_true", help="uniform random agent baseline")
    p.add_argument("--human", action="store_true",
                   help="human baseline: you play with the keyboard, the script only records HP/hits")
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--max-episode-steps", type=int, default=5000)
    p.add_argument("--reward", default=None, choices=list(C.REWARD_MODES),
                   help="reward used for the logged return (default: the run's own config.json, else race). "
                        "It does not change how the agent acts")
    p.add_argument("--human-poll-s", type=float, default=0.1)
    p.add_argument("--no-frames", action="store_true", help="do not save damage frames")
    p.add_argument("--fresh", action="store_true",
                   help="start over even if an unfinished eval is in --run-dir (default: resume it)")
    p.add_argument("--game-speed", type=float, default=None,
                   help="default: the speed the run was trained at (2.0 for --random), 1.0 for --human; 0 = don't touch")
    C.add_guard_args(p)
    C.add_backend_args(p, default=None)   # None: the run's own backend (screen for --random / --human)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-resize-window", action="store_true")
    return p


class _HumanSession:
    """Read-only wrapper: no keys are sent, we just poll HP while you play."""

    def __init__(self, inner, poll_s):
        self.inner, self.poll_s = inner, poll_s
        self.Actions = inner.Actions

    def __getattr__(self, k):
        return getattr(self.inner, k)

    def reset(self):
        input("\nPress Enter when you are in the boss room and ready to fight...")
        s = self.inner
        s.player_hp, s.boss_hp = s.hp.get_self_hp(), s.hp.get_boss_hp()
        s.record_max_hp()
        s.state = s.screen.grab()

    def step(self, move, action):
        s = self.inner
        prev_state, php, bhp = s.state, s.player_hp, s.boss_hp
        t0 = time.perf_counter()
        time.sleep(self.poll_s)
        new_php, new_bhp = s.hp.get_self_hp(), s.hp.get_boss_hp()
        t1 = time.perf_counter()
        new_state = s.screen.grab()
        t2 = time.perf_counter()
        win = new_php > 1 and new_bhp <= 1
        done = win or new_php <= 1
        if done and not win and new_bhp <= 1:
            new_bhp = bhp  # boss pointer is gone after death: keep the last real value
        s.state, s.player_hp, s.boss_hp = new_state, new_php, new_bhp
        return C.StepResult(0.0, done, win, prev_state, new_state, php, new_php, bhp, new_bhp,
                            max(0, php - new_php), t1 - t0, t2 - t1, s.boss_max_hp, s.capture_interrupted)

    def force_end_episode(self):
        pass


def eval_names(tag=""):
    """File names of one eval: tag "" -> eval.csv ..., tag "best" -> eval_best.csv ..."""
    t = ("_" + tag) if tag else ""
    return dict(csv="eval%s.csv" % t, dmg="eval%s_damage_events.csv" % t, done="EVAL%s_DONE" % t.upper(),
                meta="eval%s_meta.json" % t, prefix="eval%s_" % t,
                steps="eval%s_steps.csv" % t, boss="eval%s_boss_hits.csv" % t)


def eval_files(tag=""):
    n = eval_names(tag)
    return (n["csv"], n["dmg"], n["done"], n["meta"], n["steps"], n["boss"])


EVAL_FILES = eval_files("")  # the default eval (kept for other scripts)


def _read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _archive(run_dir, tag=""):
    """Keep an old eval as *.old_<time> (never overwrite an earlier backup)."""
    files, prefix = eval_files(tag), eval_names(tag)["prefix"]
    stamp = time.strftime("%Y%m%d_%H%M%S")
    base, n = stamp, 1
    while any(os.path.exists(os.path.join(run_dir, "%s.old_%s" % (x, stamp))) for x in files):
        n += 1
        stamp = "%s_%d" % (base, n)
    for name in files:
        path = os.path.join(run_dir, name)
        if os.path.exists(path):
            os.replace(path, "%s.old_%s" % (path, stamp))
    # the new eval reuses the frame names (eval_ep00000_...): move the old ones aside
    # (only this tag's frames: eval_ep* for the default eval, eval_best_ep* for --tag best)
    frame_dir = os.path.join(run_dir, "damage_frames")
    old = [f for f in os.listdir(frame_dir) if f.startswith(prefix + "ep") and f.endswith(".png")] if os.path.isdir(frame_dir) else []
    if old:
        dest = os.path.join(frame_dir, prefix + "old_" + stamp)
        os.makedirs(dest, exist_ok=True)
        for f in old:
            os.replace(os.path.join(frame_dir, f), os.path.join(dest, f))


def _drop_rows(path, keep):
    """Rewrite a per-step/per-hit CSV with only the rows whose episode is in `keep`.
    Returns the rows dropped."""
    rows = _read_rows(path)
    dropped = [r for r in rows if r["episode"] not in keep]
    if dropped:
        with open(path, newline="") as f:
            fields = csv.DictReader(f).fieldnames
        tmp = path + ".tmp"
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(r for r in rows if r["episode"] in keep)
        os.replace(tmp, path)
    return dropped


def _prepare_resume(run_dir, meta, fresh, tag=""):
    """Returns the eval.csv rows to continue from ([] = start over).

    Drops what an unfinished last episode left behind (hits in eval_damage_events.csv
    and their frames, steps and boss hits, without a row in eval.csv), so the files stay consistent."""
    names = eval_names(tag)
    rows = _read_rows(os.path.join(run_dir, names["csv"]))
    meta_path = os.path.join(run_dir, names["meta"])
    reason = None
    if fresh:
        reason = "--fresh"
    elif os.path.exists(os.path.join(run_dir, names["done"])):
        reason = "the previous eval had finished"
    elif rows and any(r.get("agent") != meta["agent"] or r.get("checkpoint", "") != meta["checkpoint"] for r in rows):
        reason = "%s is from a different agent/checkpoint" % names["csv"]
    elif rows and os.path.exists(meta_path):
        with open(meta_path) as f:
            old = json.load(f)
        old.setdefault("backend", C.LEGACY_CONFIG["backend"])   # evals from before the mod env
        diff = [k for k in meta if old.get(k) != meta[k]]
        if diff:
            reason = "settings changed: " + ", ".join("%s %r -> %r" % (k, old.get(k), meta[k]) for k in diff)
    if reason:
        if any(os.path.exists(os.path.join(run_dir, n)) for n in eval_files(tag)):
            print("starting a new eval (%s); old files kept as *.old_<time>" % reason)
            _archive(run_dir, tag)
        return []
    episodes = {r["episode"] for r in rows}
    orphans = _drop_rows(os.path.join(run_dir, names["dmg"]), episodes)  # hits of the episode that was cut off
    part_dir = os.path.join(run_dir, "damage_frames", "_unfinished_episodes")
    for r in orphans:
        src = os.path.join(run_dir, "damage_frames", r.get("frames") or "")
        if r.get("frames") and os.path.exists(src):
            os.makedirs(part_dir, exist_ok=True)
            os.replace(src, os.path.join(part_dir, r["frames"]))
    for k in ("steps", "boss"):
        _drop_rows(os.path.join(run_dir, names[k]), episodes)
    return rows


def main(argv=None, session_factory=None, check_keys=None):
    args = build_parser().parse_args(argv)
    os.makedirs(args.run_dir, exist_ok=True)
    C.seed_everything(args.seed)
    random.seed(args.seed)

    learner = None
    agent_kind = "random" if args.random else ("human" if args.human else "model")
    if agent_kind == "model":
        with open(os.path.join(args.run_dir, "config.json")) as f:
            cfg = json.load(f)
        learner = C.Learner(cfg, args.device)
        learner.load(os.path.join(args.run_dir, args.checkpoint))
        learner.action_net.eval()
        learner.move_net.eval()
    if args.game_speed is None:
        args.game_speed = 1.0 if agent_kind == "human" else (cfg.get("game_speed", 2.0) if learner else 2.0)
    rcfg = dict(reward="race", reward_lambda=1.0, reward_win_bonus=0.0)
    if learner:  # same reward as the run was trained with (runs older than these keys: "orig")
        rcfg = {k: cfg.get(k, C.LEGACY_CONFIG[k]) for k in rcfg}
    if args.reward is not None:
        rcfg["reward"] = args.reward
    if args.backend is None:
        args.backend = cfg.get("backend", C.LEGACY_CONFIG["backend"]) if learner else "screen"
    check_keys = check_keys or C.key_check_for(args.backend)

    meta = dict(agent=agent_kind, backend=args.backend, checkpoint=args.checkpoint if learner else "",
                eps=args.eps if agent_kind == "model" else None, game_speed=args.game_speed,
                max_episode_steps=args.max_episode_steps, python_exe=sys.executable, step_log=1, **rcfg)
    names = eval_names(args.tag)
    prev = _prepare_resume(args.run_dir, meta, args.fresh, args.tag)
    C.write_json(os.path.join(args.run_dir, names["meta"]), meta)
    episode, n_counted, wins, global_step = -1, 0, 0, 0
    if prev:
        episode = max(int(r["episode"]) for r in prev)
        n_counted = sum(r["outcome"] != "capture_lost" for r in prev)
        wins = sum(r["outcome"] == "win" for r in prev)
        global_step = int(prev[-1]["global_step"])
        C.seed_everything(args.seed + 7919 * len(prev))  # don't replay the random actions of episode 0
        random.seed(args.seed + 7919 * len(prev))
        print("resuming eval: %d/%d episodes already done (%d wins)" % (n_counted, args.episodes, wins))

    ep_log = C.CsvLogger(os.path.join(args.run_dir, names["csv"]), ["agent", "checkpoint"] + C.EPISODE_FIELDS)
    dmg = C.DamageRecorder(args.run_dir, names["dmg"],
                           frame_prob=0.0 if args.no_frames else 1.0, prefix=names["prefix"])
    steps = C.StepRecorder(args.run_dir, names["steps"], names["boss"])
    session = (session_factory or (lambda: C.make_session(args, **rcfg)))()
    if agent_kind == "human":
        session = _HumanSession(session, args.human_poll_s)

    guard = C.RunGuard(args.expect_player_hp, 0 if agent_kind == "human" else args.preflight_s,
                       max_glitches=args.max_glitches)
    code = 0
    try:
        while n_counted < args.episodes:  # capture_lost episodes are replaced, everything else counts
            episode += 1
            session.reset()
            guard.after_reset(getattr(session, "inner", session))  # human: write through to the real session
            ep = C.EpisodeStats()
            dmg.new_episode()
            steps.new_episode()
            while True:
                if check_keys():
                    raise KeyboardInterrupt
                t0 = time.perf_counter()
                boss_in, player_in = session.boss_frac, session.player_frac
                q = None
                explore = agent_kind != "model" or random.random() < args.eps
                if learner:  # Q-values also on explore steps (the step log keeps them, flagged)
                    move, action, qa, qm = learner.act_with_q(session.state, boss_in, player_in)
                    q = (qa, qm)
                if explore:
                    move, action = random.randint(0, C.N_MOVES - 1), random.randint(0, C.N_ACTIONS - 1)
                    if q is not None:  # qm was for the greedy action; the move head given the random one is not logged
                        q = (q[0], [float("nan")] * C.N_MOVES)
                if agent_kind == "human":
                    move, action = C.N_MOVES - 1, C.N_ACTIONS - 1  # unknown -> logged as stay/none
                t_select = time.perf_counter() - t0
                res = session.step(move, action)
                global_step += 1
                glitch = C.is_glitch_win(res, ep.steps)
                lost = res.interrupted
                truncated = (not res.done) and (ep.steps + 1) >= args.max_episode_steps
                if not lost:  # damage over a capture outage is not one hit
                    dmg.observe(episode, ep, global_step, move, action, res, res.done and not res.win)
                    steps.observe(episode, ep, global_step, move, action, res, boss_in, player_in,
                                  explore and agent_kind != "human", q, glitch)
                ep.add_step(move, action, res.reward, t_select, res.t_env, res.t_capture, 0.0, None)
                if res.done or truncated or glitch or lost:
                    break
            session.Actions.Nothing()
            outcome = C.episode_outcome(res, glitch, truncated)
            wins += outcome == "win"
            n_counted += outcome != "capture_lost"
            row = ep.row(episode, global_step, outcome, session, args.eps if agent_kind == "model" else 1.0)
            row.update(agent=agent_kind, checkpoint=args.checkpoint if learner else "")
            ep_log.write(row)
            guard.check_episode(outcome, ep.steps)
            print("eval episode %d/%d: %s, boss HP left %.1f%%, hits %d" % (
                n_counted, args.episodes, outcome, 100 * session.boss_frac, ep.n_hits))
            if outcome in ("glitch", "truncated") or (outcome == "capture_lost" and not res.done):
                session.force_end_episode()
        C.write_json(os.path.join(args.run_dir, names["done"]),
                     dict(episodes=args.episodes, wins=wins, agent=agent_kind, checkpoint=meta["checkpoint"],
                          tag=args.tag, game_speed=args.game_speed,
                          env=C.env_info()))
    except KeyboardInterrupt:
        print("\nevaluation stopped by user (re-run the same command to continue from episode %d)" % (n_counted + 1))
        code = 2
    except RuntimeError as e:
        print("\nGAME ERROR:", e)
        code = 3
    finally:
        ep_log.close()
        dmg.log.close()
        steps.close()
    print("win rate: %d/%d%s" % (wins, args.episodes, " (%s)" % args.checkpoint if learner else ""))
    return code


if __name__ == "__main__":
    C.require_dqn_env()
    C.hard_exit(main())
