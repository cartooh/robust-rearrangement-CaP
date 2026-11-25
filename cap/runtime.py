"""Runtime for Code-as-Policies (CaP) on the ResiP tasks (FurnitureRLSimEnv, state observations).

A policy is plain Python written against the `Robot` API below: perception calls that return the current state, and motion
primitives. One policy function is instantiated once per parallel environment and runs as a generator: every `yield` hands the
current command to the simulator for one control step (0.1 s), so ordinary sequential code with loops and branches
("move above the leg, close the gripper, if it slipped try again") runs in all environments at once.

The policy sees exactly what the state-based ResiP policies see (end-effector pose, gripper width, part poses, obstacle pose)
and acts through the same action interface (absolute end-effector pose target + gripper open/close, the env's diff-IK).
It never reads the reward or the env's success flags.

Frames: everything is in the robot base frame (x forward, y left, z up; the table surface is z = 0). Rotations are 3x3
matrices whose columns are the body axes expressed in the base frame.
"""
import traceback
import numpy as np
import torch

import furniture_bench.controllers.control_utils as C


# ----------------------------------------------------------------------------------------------------------- math helpers
def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def axis_angle(R):
    """rotation vector (axis * angle) of a rotation matrix."""
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    ang = np.arccos(c)
    if ang < 1e-7:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    n = np.linalg.norm(w)
    if n < 1e-6:  # angle ~ pi: take the axis from the largest diagonal entry
        A = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(A)))
        ax = A[:, i] / np.sqrt(max(A[i, i], 1e-12))
        return ax * ang
    return w / n * ang


def from_axis_angle(v):
    ang = np.linalg.norm(v)
    if ang < 1e-9:
        return np.eye(3)
    k = v / ang
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def rot_angle(Ra, Rb):
    """angle (rad) between two rotations."""
    return float(np.linalg.norm(axis_angle(Rb @ Ra.T)))


def yaw_of(R):
    """heading of the body x axis in the base xy plane."""
    return float(np.arctan2(R[1, 0], R[0, 0]))


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def down_rot(yaw=0.0):
    """Gripper pointing straight down. yaw = 0: the fingers open along the base y axis (gripper x axis = base x axis)."""
    return rot_z(yaw) @ rot_x(np.pi)


# ------------------------------------------------------------------------------------------------------------------ scene
class Scene:
    """Batched snapshot of the simulator state (numpy, robot base frame), refreshed once per control step."""

    def __init__(self, env, noise=None):
        """noise: kwargs of cap.noise.PoseNoise (plus seed). The policies then see noisy part / fixture poses through the
        Robot API; true_part_pos / true_part_rot keep the exact values for logs."""
        self.env = env
        self.n = env.num_envs
        self.part_names = [p.name for p in env.furniture.parts]
        self.t = 0
        self.noise = None
        self.noise_mask = None
        if noise:
            noise = dict(noise)
            bodies = noise.pop("bodies", None)       # indices of the bodies that get noise (parts in order, then the fixture)
            if bodies is not None:
                self.noise_mask = np.zeros(len(self.part_names) + 1, bool)
                self.noise_mask[list(bodies)] = True
            from cap.noise import PoseNoise
            self.noise = PoseNoise(self.n, len(self.part_names) + 1, **noise)   # last body: the fixture's front bar
        self.update()

    def update(self):
        e = self.env
        base = e.rb_states[e.base_idxs, :3]
        pos, quat = e.get_ee_pose()
        self.ee_pos = pos.cpu().numpy().astype(np.float64)
        self.ee_rot = C.quaternion_to_matrix(quat).cpu().numpy().astype(np.float64)
        self.grip = e.gripper_width().cpu().numpy()[:, 0].astype(np.float64)
        pp = e.rb_states[e.furniture_rb_indices, :7].view(self.n, -1, 7)
        self.part_pos = (pp[..., :3] - base[:, None]).cpu().numpy().astype(np.float64)
        self.part_rot = C.quaternion_to_matrix(pp[..., 3:7]).cpu().numpy().astype(np.float64)
        ob = e.rb_states[e.obstacle_front_rb_indices, :7].view(self.n, -1, 7)
        self.obstacle_pos = (ob[:, 0, :3] - base).cpu().numpy().astype(np.float64)
        self.joints = e.dof_pos[:, :7].cpu().numpy().astype(np.float64)
        self.true_part_pos, self.true_part_rot = self.part_pos, self.part_rot
        if self.noise is not None and self.noise.active:
            P = len(self.part_names)
            pos = np.concatenate([self.part_pos, self.obstacle_pos[:, None]], 1)
            rot = np.concatenate([self.part_rot, np.tile(np.eye(3), (self.n, 1, 1, 1))], 1)
            pos0, rot0 = pos, rot
            pos, rot = self.noise.apply_matrices(pos, rot)
            if self.noise_mask is not None:
                pos[:, ~self.noise_mask], rot[:, ~self.noise_mask] = pos0[:, ~self.noise_mask], rot0[:, ~self.noise_mask]
            self.part_pos, self.part_rot, self.obstacle_pos = pos[:, :P], rot[:, :P], pos[:, P]


class Robot:
    """The API a policy is written against (one instance per environment).

    Perception (all return copies, robot base frame, metres / radians):
        ee_pos() -> (3,)            fingertip centre
        ee_rot() -> (3,3)           gripper axes as columns: z = approach direction, y = direction the fingers open along
        gripper_width() -> float    distance between the fingers (0 .. max_width)
        part_pos(name) / part_rot(name) / part_pose(name)
        obstacle_pos() -> (3,)      centre of the front bar of the U-shaped fixture
        joint_positions() -> (7,)
        t                           control steps since the episode began (10 Hz)

    Control. The command (target pose + gripper) persists until changed; each `yield` executes one control step.
        set_target(pos, rot=None)   low level: set the pose target for the next step(s)
        set_gripper(closed: bool)
        yield from move_to(pos, rot=None, speed=..., rot_speed=..., tol=..., rot_tol=..., timeout=...)
        yield from move_rel(dpos, ...)
        yield from close_gripper() / open_gripper()
        yield from wait(n)
        stage(name)                 label for the logs (which step of the plan the policy is in); no effect on control
    """

    max_width = 0.065

    def __init__(self, scene, i):
        self._s, self._i = scene, i
        self.cmd_pos = scene.ee_pos[i].copy()
        self.cmd_rot = scene.ee_rot[i].copy()
        self.closed = False
        self.stage_name = "start"
        self.stage_log = [(0, "start")]
        self.notes = {}
        self.max_width = float(scene.env.max_gripper_width)

    # -- perception
    @property
    def t(self):
        return self._s.t

    def ee_pos(self):
        return self._s.ee_pos[self._i].copy()

    def ee_rot(self):
        return self._s.ee_rot[self._i].copy()

    def gripper_width(self):
        return float(self._s.grip[self._i])

    def part_pos(self, name):
        return self._s.part_pos[self._i, self._s.part_names.index(name)].copy()

    def part_rot(self, name):
        return self._s.part_rot[self._i, self._s.part_names.index(name)].copy()

    def part_pose(self, name):
        return self.part_pos(name), self.part_rot(name)

    def obstacle_pos(self):
        return self._s.obstacle_pos[self._i].copy()

    def joint_positions(self):
        return self._s.joints[self._i].copy()

    # -- logging
    def stage(self, name):
        if name != self.stage_name:
            self.stage_name = name
            self.stage_log.append((self.t, name))

    def note(self, key, value):
        self.notes[key] = value

    # -- control
    def set_target(self, pos, rot=None):
        self.cmd_pos = np.asarray(pos, dtype=np.float64).copy()
        if rot is not None:
            self.cmd_rot = np.asarray(rot, dtype=np.float64).copy()

    def set_gripper(self, closed):
        self.closed = bool(closed)

    def wait(self, n=1):
        for _ in range(int(n)):
            yield

    def move_to(self, pos, rot=None, speed=0.02, rot_speed=0.15, tol=0.004, rot_tol=0.05, timeout=80, lead=None,
                rot_lead=None, until=None):
        """Move the fingertip centre to `pos` (and the gripper to `rot`) along a straight line.

        speed / rot_speed: how far the commanded pose advances per control step (m, rad). The arm follows the command with
            a lag (the joints close about 40 % of the remaining error per step), so in free space it moves at about `speed`
            once the command is 2.5 x speed ahead.
        lead / rot_lead: the command never runs further ahead of the measured pose than this (default 3 x speed); in contact
            this bounds the pushing force, so pass a small lead for gentle contact motions.
        Stops when within tol / rot_tol of the goal, when `until()` returns True, or after `timeout` steps.
        Returns True if the goal was reached (or `until` fired).
        """
        pos = np.asarray(pos, dtype=np.float64)
        rot = self.cmd_rot.copy() if rot is None else np.asarray(rot, dtype=np.float64)
        for _ in range(int(timeout)):
            if until is not None and until():
                return True
            if np.linalg.norm(pos - self.ee_pos()) < tol and rot_angle(self.ee_rot(), rot) < rot_tol:
                self.set_target(pos, rot)
                return True
            self.step_toward(pos, rot, speed=speed, rot_speed=rot_speed, lead=lead, rot_lead=rot_lead)
            yield
        return False

    def step_toward(self, pos, rot=None, speed=0.02, rot_speed=0.15, lead=None, rot_lead=None):
        """Advance the command one step toward (pos, rot) with the same rate limits as move_to, without yielding.
        For servo loops whose goal is recomputed every step:  while not done: goal = f(measurements); robot.step_toward(*goal); yield"""
        pos = np.asarray(pos, dtype=np.float64)
        rot = self.cmd_rot.copy() if rot is None else np.asarray(rot, dtype=np.float64)
        lead = 3.0 * speed if lead is None else lead
        rot_lead = 3.0 * rot_speed if rot_lead is None else rot_lead
        p, R = self.ee_pos(), self.ee_rot()
        d = pos - self.cmd_pos
        n = np.linalg.norm(d)
        c = pos.copy() if n <= speed else self.cmd_pos + d / n * speed
        e = c - p
        ne = np.linalg.norm(e)
        if ne > lead:
            c = p + e / ne * lead
        w = axis_angle(rot @ self.cmd_rot.T)
        a = np.linalg.norm(w)
        Rc = rot.copy() if a <= rot_speed else from_axis_angle(w / a * rot_speed) @ self.cmd_rot
        w2 = axis_angle(Rc @ R.T)
        a2 = np.linalg.norm(w2)
        if a2 > rot_lead:
            Rc = from_axis_angle(w2 / a2 * rot_lead) @ R
        self.set_target(c, Rc)

    def move_rel(self, dpos, **kw):
        return (yield from self.move_to(self.ee_pos() + np.asarray(dpos, dtype=np.float64), **kw))

    def close_gripper(self, settle=3, timeout=15):
        """Close and wait until the fingers stop moving. Returns the final width."""
        self.set_gripper(True)
        last, still = None, 0
        for _ in range(int(timeout)):
            yield
            w = self.gripper_width()
            still = still + 1 if last is not None and abs(w - last) < 2e-4 else 0
            last = w
            if still >= settle:
                break
        return self.gripper_width()

    def open_gripper(self, width=None, timeout=15):
        """Open and wait until the fingers are at least `width` apart (default: nearly fully open)."""
        self.set_gripper(False)
        width = self.max_width - 0.004 if width is None else width
        for _ in range(int(timeout)):
            yield
            if self.gripper_width() >= width:
                break
        return self.gripper_width()


# ----------------------------------------------------------------------------------------------------------------- runner
def run_episode(env, policy, max_steps, log_envs=(), policy_kwargs=None, progress=None, step_hook=None, stop_when_done=True,
                obs_noise=None):
    """Reset the env and run `policy(robot, **policy_kwargs)` in every environment for max_steps control steps.

    Success is counted the way src.eval.rollout does: the env's reward (1 when a pair of parts is first assembled) summed over
    the episode equals env.n_parts_assemble.
    Returns a dict with success (n,), pairs (n,), reward step indices, per-env stage logs / notes / errors, and (for log_envs)
    per-step traces.
    """
    n = env.num_envs
    dev = env.device
    obs0 = env.reset()
    init_parts_poses = obs0["parts_poses"].cpu().numpy().copy()   # as the policies trained on states see them (AprilTag frame)
    scene = Scene(env, noise=obs_noise)
    robots = [Robot(scene, i) for i in range(n)]
    gens = [policy(r, **(policy_kwargs or {})) for r in robots]
    alive = [True] * n
    errors = {}
    finished_at = np.full(n, -1)
    rewards = np.zeros((n, max_steps), dtype=np.float32)
    K = env.n_parts_assemble
    log_envs = list(log_envs)
    trace = {k: [] for k in ("ee_pos", "ee_rot", "grip", "cmd_pos", "cmd_rot", "closed", "part_pos", "part_rot", "joints")}
    act = torch.zeros((n, 10), dtype=torch.float32, device=dev)
    for t in range(max_steps):
        scene.t = t
        for i in range(n):
            if not alive[i]:
                continue
            try:
                next(gens[i])
            except StopIteration:
                alive[i] = False
                finished_at[i] = t
            except Exception:  # a bug in the policy code for this env: hold still for the rest of the episode
                alive[i] = False
                errors[i] = traceback.format_exc()
        cp = np.stack([r.cmd_pos for r in robots])
        cr = np.stack([r.cmd_rot[:2].reshape(6) for r in robots])
        g = np.array([[1.0 if r.closed else -1.0] for r in robots])
        act[:] = torch.from_numpy(np.concatenate([cp, cr, g], 1)).to(dev)
        if log_envs:
            L = log_envs
            trace["ee_pos"].append(scene.ee_pos[L].copy()); trace["ee_rot"].append(scene.ee_rot[L].copy())
            trace["grip"].append(scene.grip[L].copy()); trace["cmd_pos"].append(cp[L].copy())
            trace["cmd_rot"].append(np.stack([robots[i].cmd_rot for i in L])); trace["closed"].append(g[L, 0] > 0)
            trace["part_pos"].append(scene.true_part_pos[L].copy()); trace["part_rot"].append(scene.true_part_rot[L].copy())
            trace["joints"].append(scene.joints[L].copy())
        if step_hook is not None:   # (t, observation before the step, robots, action): for videos
            step_hook(t, obs0, robots, act)
        obs0, rew, _, _ = env.step(act, sample_perturbations=False)
        rewards[:, t] = rew.squeeze(-1).cpu().numpy()
        scene.update()
        if progress is not None and (t + 1) % progress == 0:
            print(f"  step {t + 1}/{max_steps}  pairs>=1: {(rewards.sum(1) >= 1).sum()}  success: {(rewards.sum(1) == K).sum()}/{n}", flush=True)
        if stop_when_done and (rewards.sum(1) == K).all():
            break
    pairs = rewards.sum(1)
    out = dict(
        success=pairs == K, pairs=pairs, n_pairs_total=K, steps_run=t + 1,
        reward_steps=[np.flatnonzero(rewards[i] > 0).tolist() for i in range(n)],
        stage_logs=[r.stage_log for r in robots], final_stage=[r.stage_name for r in robots],
        notes=[r.notes for r in robots], errors=errors, finished_at=finished_at,
        final_part_pos=scene.true_part_pos.copy(), final_part_rot=scene.true_part_rot.copy(),
        final_ee_pos=scene.ee_pos.copy(), part_names=scene.part_names, init_parts_poses=init_parts_poses,
    )
    if log_envs:
        out["trace"] = {k: np.stack(v, 0) for k, v in trace.items()}
        out["trace_envs"] = log_envs
    return out


def make_env(task, num_envs, randomness="low", bank=None, seed=None, rows=None, images=False):
    """The environment the public ResiP weights are evaluated in: state observations, rot_6d absolute pose actions, diff-IK.
    bank: path of a scene bank (.npz, see cap/bank.py); env i starts from row i (or rows[i])."""
    import isaacgym  # noqa: F401
    if seed is not None:
        import random
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if bank:
        from cap import bank as scene_bank
        scene_bank.use(bank, np.arange(num_envs) if rows is None else rows)
    from src.gym import get_rl_env
    return get_rl_env(gpu_id=0, task=task, num_envs=num_envs, randomness=randomness, observation_space="image" if images else "state",
                      max_env_steps=5000, resize_img=False, act_rot_repr="rot_6d", action_type="pos", headless=True)
