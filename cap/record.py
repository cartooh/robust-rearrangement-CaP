"""Record episodes of a CaP policy or of a learned checkpoint with the full simulator state of every control step, so that the
motion can be inspected and re-rendered later (cap/render.py) without keeping images.

  python -m cap.record <task> <bank.npz> <max_steps> <out.npz> (--cap <policy module> [--kw '{}'] | --ckpt <actor_chkpt.pt>)
        [--n-envs 128 | --rows a,b,..] [--seed s] [--noise bias_mm,bias_deg,white_mm,white_deg] [--noise-bodies 0,1] [--images]
  python -m cap.record extract <run.npz> <env index> <episode.npz> [--tail 20]      one episode as a small file

Per env and step (state before the action of that step): root (bodies, 7) position + quaternion of every actor, q (9) robot
joints, grip command, parts (P*7, the observation the learned policies get), stage name (CaP only). Plus the step of each
reward, success, bank rows and, for CaP, the notes the policy wrote.
"""
import argparse, json, importlib, sys
import numpy as np

KEYS = ("root", "q", "grip", "parts", "width", "stage")


def extract(run, e, out, tail=20):
    z = np.load(run, allow_pickle=True)
    rs = [int(x) for x in z["reward_steps"][e] if x >= 0]
    T = z["root"].shape[1] if not bool(z["success"][e]) else min(z["root"].shape[1], rs[-1] + 1 + tail)
    d = {k: z[k][e, :T] for k in KEYS if k in z.files}
    for k in ("front", "wrist"):
        if k in z.files: d[k] = z[k][e, :T]
    np.savez_compressed(out, **d, reward_steps=np.array(rs), success=bool(z["success"][e]), row=int(z["rows"][e]),
                        bank=str(z["bank"]), task=str(z["task"]), label=str(z["label"]), noise=str(z["noise"]),
                        notes=str(z["notes"][e]) if "notes" in z.files else "", max_steps=int(z["root"].shape[1]))
    print(f"episode env {e} (bank row {int(z['rows'][e])}) success {bool(z['success'][e])} steps {T} -> {out}")


def main():
    import isaacgym  # noqa: F401
    import torch
    from cap.runtime import make_env, run_episode
    from cap.noise import PoseNoise, parse as parse_noise
    ap = argparse.ArgumentParser()
    ap.add_argument("task"); ap.add_argument("bank"); ap.add_argument("max_steps", type=int); ap.add_argument("out")
    ap.add_argument("--cap", default=None); ap.add_argument("--kw", default="{}"); ap.add_argument("--ckpt", default=None)
    ap.add_argument("--n-envs", type=int, default=128); ap.add_argument("--rows", default=None); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise", default=None); ap.add_argument("--noise-bodies", default=None)
    ap.add_argument("--images", action="store_true", help="also keep the camera images (large; for checking cap/render.py)")
    a = ap.parse_args()
    rows = [int(x) for x in a.rows.split(",")] if a.rows else list(range(a.n_envs)); N = len(rows)
    env = make_env(a.task, N, bank=a.bank, rows=rows, images=a.images, seed=a.seed)
    K = env.n_parts_assemble
    rec = {k: [] for k in KEYS + ("front", "wrist")}

    def grab(obs, act, stages):
        env.isaac_gym.refresh_actor_root_state_tensor(env.sim)
        rec["root"].append(env.root_tensor.view(N, -1, 13)[:, :, :7].cpu().numpy().copy())
        rec["q"].append(env.dof_pos.cpu().numpy().copy()); rec["grip"].append(act[:, -1].cpu().numpy().copy())
        rec["parts"].append(obs["parts_poses"].cpu().numpy().copy())
        rec["width"].append(obs["robot_state"]["gripper_width"].cpu().numpy()[:, 0].copy()); rec["stage"].append(list(stages))
        if a.images:
            rec["front"].append(obs["color_image2"][:, ::2, ::2].cpu().numpy().astype(np.uint8))
            rec["wrist"].append(obs["color_image1"][:, ::4, ::4].cpu().numpy().astype(np.uint8))

    notes = None
    if a.cap:
        noise = dict(parse_noise(a.noise), seed=a.seed) if a.noise else None
        if noise and a.noise_bodies: noise["bodies"] = [int(x) for x in a.noise_bodies.split(",")]
        mod = importlib.import_module(f"cap.policies.{a.cap}")
        o = run_episode(env, mod.policy, a.max_steps, policy_kwargs=json.loads(a.kw), obs_noise=noise, stop_when_done=False,
                        step_hook=lambda t, obs, robots, act: grab(obs, act, [r.stage_name for r in robots]))
        rew_steps = o["reward_steps"]
        notes = [json.dumps(dict(n, final_stage=s), default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
                 for n, s in zip(o["notes"], o["final_stage"])]
    else:
        from cap.actor import load_actor
        actor, cfg = load_actor(a.ckpt)
        obs = env.reset(); actor.reset()
        noise = PoseNoise(N, obs["parts_poses"].shape[1] // 7, seed=a.seed, **parse_noise(a.noise)) if a.noise else None
        rew_steps = [[] for _ in range(N)]
        with torch.no_grad():
            for t in range(a.max_steps):
                ob = dict(obs); ob["robot_state"] = env.filter_and_concat_robot_state(obs["robot_state"])
                if noise is not None and noise.active:
                    pp = obs["parts_poses"]; x = pp.cpu().numpy(); y = noise.apply_pose7(x)
                    if a.noise_bodies:
                        keep = np.ones(x.shape[1], bool)
                        for b in a.noise_bodies.split(","): keep[int(b) * 7:int(b) * 7 + 7] = False
                        y[:, keep] = x[:, keep]
                    ob["parts_poses"] = torch.from_numpy(y).to(pp.device, pp.dtype)
                act = actor.action(ob)
                grab(obs, act, [""] * N)
                obs, rew, _, _ = env.step(act, sample_perturbations=False)
                for e in np.flatnonzero(rew.squeeze(-1).cpu().numpy() > 0):
                    rew_steps[e].append(t)
    success = np.array([len(r) == K for r in rew_steps])
    out = {k: (np.array(rec[k]).T if k == "stage" else np.stack(rec[k], 1).astype(np.float32 if k not in ("front", "wrist") else np.uint8))
           for k in rec if rec[k]}
    if notes: out["notes"] = np.array(notes)
    np.savez_compressed(a.out, **out, rows=np.array(rows), success=success, bank=a.bank, task=a.task, label=a.cap or a.ckpt.split("/")[-2] + "/" + a.ckpt.split("/")[-1],
                        noise=a.noise or "", reward_steps=np.array([r[:K] + [-1] * (K - len(r)) for r in rew_steps]))
    print(f"RECORD {a.task} {a.cap or a.ckpt} success {int(success.sum())}/{N} failures at envs {np.flatnonzero(~success).tolist()}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "extract":
        ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("run"); ap.add_argument("env", type=int); ap.add_argument("out")
        ap.add_argument("--tail", type=int, default=20); b = ap.parse_args()
        extract(b.run, b.env, b.out, b.tail)
    else:
        main()
