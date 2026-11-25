"""Re-render the camera images of a recorded episode (cap/record.py extract) from its simulator states: every recorded state is
written into a one-env simulator and drawn, without running the policy again.

  VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json python -m cap.render <episode.npz> <frames.npz>
Writes front (T, H, W, 3) and wrist frames next to a copy of the episode's numbers (the input of cap/compose_video.py).
"""
import sys
import isaacgym  # noqa: F401
import numpy as np, torch
from cap.runtime import make_env
from cap import bank as scene_bank

ep = dict(np.load(sys.argv[1], allow_pickle=True)); T = len(ep["q"])
env = make_env(str(ep["task"]), 1, images=True, seed=0)
env.reset()
idx = torch.zeros(1, dtype=torch.long, device=env.device)
if hasattr(env, "_moving_bulbs") and env._moving_bulbs is not None:
    env._moving_bulbs[:] = True   # lamp: do not pin the bulb to the rest pose of this env's own reset
front, wrist = [], []
for t in range(T):
    root = np.zeros((1,) + ep["root"][t].shape[:1] + (13,), np.float32); root[0, :, :7] = ep["root"][t]
    state = dict(root=root, dof_pos=ep["q"][t][None], dof_vel=np.zeros((1, 9), np.float32), grip=ep["grip"][t][None])
    scene_bank._write_state(env, idx, state, np.array([0]))
    env.refresh()
    obs = env.get_observation()
    front.append(obs["color_image2"][0, ::2, ::2].cpu().numpy().astype(np.uint8))
    wrist.append(obs["color_image1"][0, ::4, ::4].cpu().numpy().astype(np.uint8))
keep = {k: v for k, v in ep.items() if k not in ("front", "wrist")}
np.savez_compressed(sys.argv[2], **keep, front=np.stack(front), wrist=np.stack(wrist))
print("RENDER", sys.argv[1], "frames", np.stack(front).shape)
