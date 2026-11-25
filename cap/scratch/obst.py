import isaacgym  # noqa
import numpy as np, torch
from cap.runtime import make_env, Scene
env = make_env("one_leg", 4, seed=1); env.reset()
np.set_printoptions(precision=4, suppress=True, linewidth=200)
print("obstacle_initial_pos(sim)", env.obstacle_initial_pos.cpu().numpy())
rt = env.root_pos[:, env.obstacles_idx_list].cpu().numpy(); print("root obst env0..3\n", rt)
print("rel to front:", rt[:, 1] - rt[:, 0], rt[:, 2] - rt[:, 0])
print("root quat obst", env.root_quat[0, env.obstacles_idx_list].cpu().numpy())
print("base", env.rb_states[env.base_idxs, :3][0].cpu().numpy())
