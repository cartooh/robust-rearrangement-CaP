import sys
import isaacgym  # noqa
import numpy as np, torch
from cap.runtime import make_env, Scene
task = sys.argv[1]
env = make_env(task, 2, seed=0); env.reset(); s = Scene(env)
np.set_printoptions(precision=3, suppress=True, linewidth=200)
for k, nme in enumerate(s.part_names):
    print(nme, "pos", s.part_pos[0, k], "\n R cols(x,y,z axes in base):\n", s.part_rot[0, k])
print("ee", s.ee_pos[0], "\n", s.ee_rot[0], "grip", s.grip[0])
e = env; base = e.rb_states[e.base_idxs, :3]
for nm in ("obstacle_front_rb_indices", "obstacle_left_rb_indices", "obstacle_right_rb_indices"):
    if hasattr(e, nm):
        print(nm, (e.rb_states[getattr(e, nm), :3].view(2, -1, 3)[0] - base[0]).cpu().numpy())
print([k for k in dir(e) if "obstacle" in k])
print("default dof", e.default_dof_pos, "joints", s.joints[0])
print("dof props", e.isaac_gym.get_actor_dof_properties(e.envs[0], e.franka_handles[0]) if hasattr(e, "franka_handles") else "")
