"""Route segments (modules/segment_env.py): the rule pipeline vs the learned segment policy, on the
fixed eval set of train_segment_btr.py (SegmentEnv seeded EVAL_SEED + 100 k for k in --sets, a fresh
level load per segment, --episodes each).

    python fullrun/tests/segment_eval.py --port 5560 --policy rule
    python fullrun/tests/segment_eval.py --port 5560 --policy fullrun/runs/segment_btr/seed0 --ckpt eval_500000.pt

rule: planner/rules.run_level to the segment's target (navigate, stopped by a mob near at our
height; the rule FightMobs; on, past the mobs it cannot reach), no flask, with the segment's frame
limit. Learned: greedy actions in the env. Same outcome names: arrived / dead / timeout (rule: also
fail, navigation gave up). Writes fullrun/out/segment_eval_<tag>.json.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from bridge import Bridge, ensure_game  # noqa: E402
from modules.segment_env import ARRIVE_R, SegmentEnv  # noqa: E402
from modules.state_env import STEP_FRAMES  # noqa: E402

EVAL_SEED = 777


def run_rule(env, b):
    from planner.rules import run_level
    T = env.target
    s0 = b.call(cmd="state")
    r = run_level(b, target={"cell": list(T), "radius": ARRIVE_R}, max_frames=env.max_steps_ep * STEP_FRAMES)
    b.call(cmd="release")
    h = b.call(cmd="state")["hero"]
    d = env.to_T.get(env.lg.G.nearest_node(h["cx"], h["cy"], max_d=2)) if h else None
    out = {"success": "arrived"}.get(r["status"], r["status"])
    return dict(outcome=out, frames=r["frames"], hp_lost=r["hp_lost"], options=r["options"],
                deaths=b.call(cmd="state")["deaths"] - s0["deaths"],
                progress=round(1 - d / env.d0, 3) if d is not None and env.d0 else None)


def run_learned(env, pol, obs):
    while True:
        obs, r, te, tr, info = env.step(pol.greedy(obs))
        if te or tr:
            return dict(outcome=info["outcome"], frames=info["steps"] * STEP_FRAMES, hp_lost=info["hp_lost"],
                        kills=info["kills"], progress=info["progress"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=5560)
    ap.add_argument("--policy", default="rule")
    ap.add_argument("--ckpt", default="final.pt")
    ap.add_argument("--sets", default="0,1,2,3")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    b = Bridge(args.port, timeout=120)
    ensure_game(b)
    b.call(cmd="fullstate", on=True)
    b.call(cmd="vsync", on=False)
    pol = None
    if args.policy != "rule":
        from modules.state_iqn import load_segment_policy
        pol = load_segment_policy(args.policy, args.ckpt)
    rows = []
    for k in [int(x) for x in args.sets.split(",")]:
        env = SegmentEnv(b, seed=EVAL_SEED + 100 * k, verbose=False, episodes_per_level=1)
        for e in range(args.episodes):
            obs = env.reset()
            t0 = time.perf_counter()
            res = run_rule(env, b) if pol is None else run_learned(env, pol, obs)
            row = dict(set=k, episode=e, level=env.level, level_seed=env.level_seed, target=env.ep_info["target"],
                       start=env.ep_info["start"], goal=env.ep_info["goal"], d0=env.ep_info["d0"],
                       gear=env.gear["items"], wall_s=round(time.perf_counter() - t0, 1), **res)
            rows.append(row)
            print(json.dumps({k2: row[k2] for k2 in ("set", "episode", "level", "target", "d0", "outcome", "frames",
                                                     "hp_lost", "progress")}), flush=True)
    n = len(rows)
    outc = {}
    for r in rows:
        outc[r["outcome"]] = outc.get(r["outcome"], 0) + 1
    per_level = {}
    for r in rows:
        a = per_level.setdefault(r["level"], dict(n=0, arrived=0, dead=0))
        a["n"] += 1
        a["arrived"] += r["outcome"] == "arrived"
        a["dead"] += r["outcome"] == "dead"
    arr = [r for r in rows if r["outcome"] == "arrived"]
    summ = dict(policy=args.policy, ckpt=args.ckpt if pol else None, n=n, outcomes=outc, per_level=per_level,
                hp_lost=round(sum(r["hp_lost"] for r in rows) / n, 3),
                frames_arrived=round(sum(r["frames"] for r in arr) / max(1, len(arr))))
    print(json.dumps(summ))
    tag = args.tag or ("rule" if pol is None else os.path.basename(os.path.normpath(args.policy)) + "_" + args.ckpt[:-3])
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    with open(os.path.join(HERE, "out", f"segment_eval_{tag}.json"), "w") as f:
        json.dump(dict(summary=summ, rows=rows), f, indent=1)
    b.call(cmd="seed", seed=None)
    b.close()


if __name__ == "__main__":
    main()
