"""Run a CaP policy in the simulator and count successes.

usage: python -m cap.run <task> <policy module under cap.policies, e.g. one_leg_v1> [--n-envs 128] [--max-steps 700]
           [--bank scenes.npz] [--seed 0] [--randomness low] [--out result.json] [--trace 0 1 2] [--rounds 1]
"""
import argparse, json, importlib, time, os, sys
import isaacgym  # noqa: F401  (must be imported before torch)
import numpy as np

from cap.runtime import make_env, run_episode

ap = argparse.ArgumentParser()
ap.add_argument("task"); ap.add_argument("policy")
ap.add_argument("--n-envs", type=int, default=128); ap.add_argument("--max-steps", type=int, default=700)
ap.add_argument("--rounds", type=int, default=1, help="episodes per env (random scenes only; a bank gives one round)")
ap.add_argument("--bank", default=None); ap.add_argument("--seed", type=int, default=None)
ap.add_argument("--randomness", default="low"); ap.add_argument("--out", default=None)
ap.add_argument("--trace", type=int, nargs="*", default=[], help="env indices whose per-step traces are saved to <out>.npz")
ap.add_argument("--kw", default="{}", help="JSON dict of keyword arguments for the policy")
ap.add_argument("--rows", default=None, help="with --bank: comma-separated bank rows (env i starts from rows[i]); sets --n-envs")
ap.add_argument("--noise", default=None, help="observation noise on the part poses: bias_mm,bias_deg,white_mm,white_deg (cap/noise.py)")
ap.add_argument("--noise-bodies", default=None, help="indices of the bodies that get the noise (parts in order, fixture last; default all)")
a = ap.parse_args()

mod = importlib.import_module(f"cap.policies.{a.policy}")
rows = [int(x) for x in a.rows.split(",")] if a.rows else None
if rows: a.n_envs = len(rows)
env = make_env(a.task, a.n_envs, randomness=a.randomness, bank=a.bank, seed=a.seed, rows=rows)
kw = json.loads(a.kw)
from cap.noise import parse as parse_noise
noise = dict(parse_noise(a.noise), seed=a.seed or 0) if a.noise else None
if noise and a.noise_bodies: noise["bodies"] = [int(x) for x in a.noise_bodies.split(",")]
res = []
t0 = time.time()
for r in range(a.rounds):
    o = run_episode(env, mod.policy, a.max_steps, log_envs=a.trace if r == 0 else (), policy_kwargs=kw, progress=100, obs_noise=noise)
    res.append(o)
    print(f"round {r}: success {int(o['success'].sum())}/{a.n_envs}  errors {len(o['errors'])}  steps {o['steps_run']}  {time.time() - t0:.0f}s", flush=True)
succ = np.concatenate([o["success"] for o in res]); pairs = np.concatenate([o["pairs"] for o in res])
final = [s for o in res for s in o["final_stage"]]
print(f"RESULT {a.task} {a.policy} success {int(succ.sum())}/{len(succ)} = {succ.mean():.3f}")
fs = {}
for s, ok in zip(final, succ):
    fs.setdefault(s, [0, 0]); fs[s][0 if ok else 1] += 1
print("final stage (success, failure):", json.dumps(dict(sorted(fs.items(), key=lambda kv: -kv[1][1]))))
for i, e in list(res[0]["errors"].items())[:3]:
    print(f"policy error in env {i}:\n{e}")
if a.out:
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    d = dict(task=a.task, policy=a.policy, n=int(len(succ)), n_envs=a.n_envs, rounds=a.rounds, max_steps=a.max_steps,
             bank=a.bank, seed=a.seed, randomness=a.randomness, kw=kw, noise=a.noise, noise_bodies=a.noise_bodies, rows=rows, n_success=int(succ.sum()), success_rate=float(succ.mean()),
             success=succ.astype(int).tolist(), pairs=pairs.astype(int).tolist(), final_stage=final,
             reward_steps=[x for o in res for x in o["reward_steps"]],
             stage_logs=[x for o in res for x in o["stage_logs"]], notes=[x for o in res for x in o["notes"]],
             n_policy_errors=sum(len(o["errors"]) for o in res), final_stage_counts=fs,
             init_parts_poses=np.concatenate([o["init_parts_poses"] for o in res]).round(5).tolist())
    json.dump(d, open(a.out, "w"), default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    if a.trace:
        np.savez_compressed(os.path.splitext(a.out)[0] + ".npz", envs=np.array(res[0]["trace_envs"]), **res[0]["trace"])
