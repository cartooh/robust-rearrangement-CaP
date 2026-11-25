"""probe: which forward-pitched gripper poses are reachable without saturating a joint (env index selects the target)."""
import numpy as np
from cap.runtime import rot_y, down_rot
XS = [0.46, 0.53, 0.60, 0.66]
PITCH = [30, 45, 55, 65]
LIM = np.array([[-2.897, 2.897], [-1.763, 1.763], [-2.897, 2.897], [-3.072, -0.07], [-2.897, 2.897], [-0.018, 3.753], [-2.897, 2.897]])


def policy(robot, y=0.05, z=0.11, yaw=0.0):
    i = robot._i
    x, pitch = XS[i % 4], np.radians(PITCH[(i // 4) % 4])
    R0 = down_rot(yaw)
    yield from robot.move_to([0.45, y, 0.2], R0, speed=0.03, timeout=60)
    R = rot_y(-pitch) @ R0        # approach direction tilts toward +x
    ok = yield from robot.move_to([x, y, z], R, speed=0.02, rot_speed=0.1, timeout=120, tol=0.003, rot_tol=0.03)
    yield from robot.wait(5)
    j = robot.joint_positions()
    m = np.minimum(j - LIM[:, 0], LIM[:, 1] - j)
    robot.note("x_pitch", [x, np.degrees(pitch)]); robot.note("reached", float(ok)); robot.note("j", j.tolist())
    robot.note("margin", float(m.min())); robot.note("margin_joint", float(np.argmin(m) + 1))
    robot.note("pos_err_mm", float(np.linalg.norm(robot.ee_pos() - np.array([x, y, z])) * 1000))
