import sys, time
import isaacgym  # noqa
import torch, numpy as np
from src.gym import get_rl_env
task = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 4
env = get_rl_env(gpu_id=0, task=task, num_envs=n, randomness="low", observation_space="state", max_env_steps=5000,
                 resize_img=False, act_rot_repr="rot_6d", action_type="pos", headless=True)
obs = env.reset()
np.set_printoptions(precision=4, suppress=True, linewidth=200)
print("obs keys", {k: (v.shape if hasattr(v, 'shape') else {kk: vv.shape for kk, vv in v.items()}) for k, v in obs.items()})
print("parts", [p.name for p in env.furniture.parts])
pp = env.get_parts_poses(sim_coord=True).view(n, -1, 7).cpu().numpy()
base = env.rb_states[env.base_idxs, :3].cpu().numpy()
print("base pos sim", base[0])
for i, p in enumerate(env.furniture.parts):
    print(p.name, "pos(robot)", pp[0, i, :3] - base[0], "quat", pp[0, i, 3:], "| env1", pp[1, i, :3] - base[1], pp[1, i, 3:])
ob = env.get_obstacle_pose(sim_coord=True).view(n, -1, 7).cpu().numpy()
print("obstacle front", ob[0, 0, :3] - base[0], ob[0, 0, 3:], "| env1", ob[1, 0, :3] - base[1])
ee_pos, ee_quat = env.get_ee_pose()
print("ee", ee_pos[0].cpu().numpy(), ee_quat[0].cpu().numpy(), "grip w", env.gripper_width()[0].cpu().numpy())
print("act low/high", env.act_low[0].cpu().numpy(), env.act_high[0].cpu().numpy())
print("max grip width", env.max_gripper_width, "sim_steps", env.sim_steps, "pos_scalar", env.pos_scalar, env.rot_scalar)
print("assembled_rel_poses", env.assembled_rel_poses.cpu().numpy(), "pos thr", env.furniture.assembled_pos_threshold, "ori bound", env.furniture.ori_bound, "position_only", env.furniture.position_only)
print("april_to_sim", np.asarray(env.april_to_sim_mat)); print("franka_from_origin", env.franka_from_origin_mat)
# speed
from src.common.geometry import np_rot_6d_to_matrix
import furniture_bench.controllers.control_utils as C
R = C.quaternion_to_matrix(ee_quat)  # check convention below
print("ee R", R[0].cpu().numpy())
a = torch.cat([ee_pos, R[:, :2, :].reshape(n, 6), -torch.ones(n, 1, device=ee_pos.device)], 1)
t = time.time()
for _ in range(50): obs, r, d, _ = env.step(a)
print("steps/s", 50 / (time.time() - t), "n", n)
ee2, q2 = env.get_ee_pose(); print("ee drift after hold", (ee2 - ee_pos).abs().max().item(), (q2 - ee_quat).abs().max().item())
