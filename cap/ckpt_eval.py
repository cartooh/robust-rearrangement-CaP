"""Evaluate a learned checkpoint (public BC / ResiP) the way cap.run evaluates a CaP policy, with two
knobs: the randomness level of the env and observation noise on the part poses.

  python -m cap.ckpt_eval <task> <actor_chkpt.pt> [--n-envs 128] [--max-steps 700] [--bank b.npz] [--seed s]
        [--randomness low] [--noise bias_mm,bias_deg,white_mm,white_deg] [--out result.json]
"""
import argparse, json, os, time
import isaacgym  # noqa: F401
import numpy as np, torch

from cap.runtime import make_env
from cap.noise import PoseNoise, parse as parse_noise

ap = argparse.ArgumentParser()
ap.add_argument("task"); ap.add_argument("ckpt")
ap.add_argument("--n-envs", type=int, default=128); ap.add_argument("--max-steps", type=int, default=700)
ap.add_argument("--bank", default=None); ap.add_argument("--seed", type=int, default=None)
ap.add_argument("--randomness", default="low"); ap.add_argument("--noise", default=None); ap.add_argument("--out", default=None)
ap.add_argument("--noise-bodies", default=None, help="comma-separated indices of the pose blocks the noise is applied to (default: all)")
a = ap.parse_args()

env = make_env(a.task, a.n_envs, randomness=a.randomness, bank=a.bank, seed=a.seed)
from cap.actor import load_actor
actor, cfg = load_actor(a.ckpt)
K = env.n_parts_assemble; n = a.n_envs
obs = env.reset(); actor.reset()
init = obs["parts_poses"].cpu().numpy().copy()
noise = PoseNoise(n, init.shape[1] // 7, seed=a.seed or 0, **parse_noise(a.noise)) if a.noise else None
rew = np.zeros((n, a.max_steps), dtype=np.float32); t0 = time.time()
with torch.no_grad():
    for t in range(a.max_steps):
        ob = dict(obs); ob["robot_state"] = env.filter_and_concat_robot_state(obs["robot_state"])
        if noise is not None and noise.active:
            pp = obs["parts_poses"]
            x = pp.cpu().numpy(); y = noise.apply_pose7(x)
            if a.noise_bodies:
                keep = np.ones(x.shape[1], bool)
                for b in a.noise_bodies.split(","): keep[int(b) * 7:int(b) * 7 + 7] = False
                y[:, keep] = x[:, keep]
            ob["parts_poses"] = torch.from_numpy(y).to(pp.device, pp.dtype)
        obs, r, _, _ = env.step(actor.action(ob), sample_perturbations=False)
        rew[:, t] = r.squeeze(-1).cpu().numpy()
        if (t + 1) % 100 == 0:
            print(f"  step {t + 1}/{a.max_steps} success {(rew.sum(1) == K).sum()}/{n}", flush=True)
        if (rew.sum(1) == K).all():
            break
succ = rew.sum(1) == K
print(f"RESULT {a.task} {os.path.basename(a.ckpt)} success {int(succ.sum())}/{n} = {succ.mean():.3f}  {time.time() - t0:.0f}s")
if a.out:
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(task=a.task, policy="/".join(a.ckpt.split("/")[-2:]), n=n, max_steps=a.max_steps, bank=a.bank, seed=a.seed, randomness=a.randomness,
                   noise=a.noise, noise_bodies=a.noise_bodies, n_success=int(succ.sum()), success_rate=float(succ.mean()), success=succ.astype(int).tolist(),
                   pairs=rew.sum(1).astype(int).tolist(), init_parts_poses=init.round(5).tolist()), open(a.out, "w"))
