"""Scene banks: the full simulator state of n freshly reset environments, stored in one .npz, so that different policies can be
started from identical scenes (paired comparison).

  states = [snapshot(env, e) for e in range(env.num_envs)];  save(path, states)
  use(path, rows)   # before the env is built: from then on every reset puts env i into bank row rows[i]

File layout: root (n, bodies, 13) actor root states, dof_pos / dof_vel (n, 9) robot joints, grip (n,) last gripper command,
bulb_pinned (n,) for lamp (the env keeps the bulb at its rest pose until the hand comes near it).
"""
import numpy as np
import torch


def snapshot(env, e):
    env.isaac_gym.refresh_actor_root_state_tensor(env.sim)   # env.refresh() leaves the root state tensor stale
    s = dict(root=env.root_tensor.view(env.num_envs, -1, 13)[e].cpu().numpy().copy(),
             dof_pos=env.dof_pos[e].cpu().numpy().copy(), dof_vel=env.dof_vel[e].cpu().numpy().copy(),
             grip=float(env.last_grasp[e].item()))
    if getattr(env, "_moving_bulbs", None) is not None:
        s["bulb_pinned"] = bool(not env._moving_bulbs[e].item())
    return s


def save(path, states, extra=None):
    out = {k: np.stack([s[k] for s in states]) for k in ("root", "dof_pos", "dof_vel")}
    out["grip"] = np.array([s["grip"] for s in states], np.float32)
    if all("bulb_pinned" in s for s in states):
        out["bulb_pinned"] = np.array([s["bulb_pinned"] for s in states], bool)
    out.update({k: np.asarray(v) for k, v in (extra or {}).items()})
    np.savez_compressed(path, **out)


def _write_state(env, idx, bank, rows):
    from isaacgym import gymtorch
    gym, dev = env.isaac_gym, env.device
    as_t = lambda k: torch.tensor(bank[k][rows], device=dev, dtype=torch.float32)
    env.root_tensor.view(env.num_envs, -1, 13)[idx] = as_t("root")
    actors = env.actor_idx_by_env[idx].reshape(-1).to(torch.int32)
    assert gym.set_actor_root_state_tensor_indexed(env.sim, gymtorch.unwrap_tensor(env.root_tensor),
                                                   gymtorch.unwrap_tensor(actors), len(actors))
    env.dof_pos[idx] = as_t("dof_pos"); env.dof_vel[idx] = as_t("dof_vel")
    robots = env.franka_actor_idxs_all_t[idx].reshape(-1).to(torch.int32)
    assert gym.set_dof_state_tensor_indexed(env.sim, gymtorch.unwrap_tensor(env.dof_states),
                                            gymtorch.unwrap_tensor(robots), len(robots))
    assert gym.set_dof_position_target_tensor_indexed(env.sim, gymtorch.unwrap_tensor(env.dof_pos.contiguous()),
                                                      gymtorch.unwrap_tensor(robots), len(robots))
    env.last_grasp[idx] = as_t("grip")


def _restore_bulb_pin(env, idx, bank, rows):
    if "bulb_pinned" not in bank:
        env._moving_bulbs[idx] = True
        return
    env._moving_bulbs[idx] = ~torch.tensor(bank["bulb_pinned"][rows], device=env.device, dtype=torch.bool)
    env.lb_rest_poses[idx, :3] = env.root_pos[idx, env.bulb_idx_list]
    env.lb_rest_poses[idx, 3:7] = env.root_quat[idx, env.bulb_idx_list]


def use(path, rows):
    """Patch FurnitureRLSimEnv.reset: after the normal randomised reset, env i is put into bank row rows[i]."""
    from furniture_bench.envs import furniture_rl_sim_env as M
    bank = dict(np.load(path)); n = len(bank["grip"]); rows = np.asarray(rows) % n
    plain_reset = M.FurnitureRLSimEnv.reset

    def reset(self, env_idxs=None):
        plain_reset(self, env_idxs)
        if env_idxs is None:
            env_idxs = torch.arange(self.num_envs, device=self.device, dtype=torch.int32)
        idx = env_idxs.long(); r = rows[env_idxs.cpu().numpy()]
        _write_state(self, idx, bank, r)
        self.already_assembled[idx] = 0; self.env_steps[idx] = 0
        if self.furniture_name == "lamp":
            _restore_bulb_pin(self, idx, bank, r)
        self.refresh()
        return self.get_observation()

    M.FurnitureRLSimEnv.reset = reset
    print(f"SCENE BANK: {n} states from {path}", flush=True)
