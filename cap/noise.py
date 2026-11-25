"""Observation noise on the part poses, to measure how much a policy depends on exact (privileged) state.

Two components, both Gaussian and isotropic (std per axis; rotation as a small axis-angle vector applied on the left):
  bias   drawn once per episode and part, constant over the episode  (calibration / pose-estimation offset)
  white  drawn independently every control step                      (frame-to-frame jitter)
The same generator serves the CaP runtime (rotation matrices, robot base frame) and the learned checkpoints (pos + xyzw
quaternion blocks of obs["parts_poses"]); the distribution does not depend on the frame.
"""
import numpy as np


def _rotvec_to_matrix(v):
    a = np.linalg.norm(v, axis=-1, keepdims=True)
    k = v / np.maximum(a, 1e-12)
    K = np.zeros(v.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0] = -k[..., 2], k[..., 1], k[..., 2]
    K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -k[..., 0], -k[..., 1], k[..., 0]
    s, c = np.sin(a)[..., None], np.cos(a)[..., None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def _matrix_to_quat_xyzw(R):
    """batched, w >= 0 branch only (the rotations here are small)"""
    w = 0.5 * np.sqrt(np.maximum(1e-12, 1 + R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]))
    return np.stack([(R[..., 2, 1] - R[..., 1, 2]) / (4 * w), (R[..., 0, 2] - R[..., 2, 0]) / (4 * w),
                     (R[..., 1, 0] - R[..., 0, 1]) / (4 * w), w], -1)


def _qmul(a, b):
    ax, ay, az, aw = np.moveaxis(a, -1, 0); bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)


class PoseNoise:
    def __init__(self, n, n_bodies, bias_mm=0.0, bias_deg=0.0, white_mm=0.0, white_deg=0.0, seed=0):
        self.rng = np.random.default_rng(seed)
        self.shape = (n, n_bodies, 3)
        self.white = (white_mm * 1e-3, np.radians(white_deg))
        self.bias_p = self.rng.normal(0, 1, self.shape) * bias_mm * 1e-3
        self.bias_r = self.rng.normal(0, 1, self.shape) * np.radians(bias_deg)
        self.active = any(x > 0 for x in (bias_mm, bias_deg, white_mm, white_deg))

    def sample(self):
        """-> position offsets (n, B, 3) and rotation vectors (n, B, 3) for this step"""
        dp = self.bias_p + self.rng.normal(0, 1, self.shape) * self.white[0]
        dr = self.bias_r + self.rng.normal(0, 1, self.shape) * self.white[1]
        return dp, dr

    def apply_matrices(self, pos, rot):
        """pos (n, B, 3), rot (n, B, 3, 3) -> noisy copies"""
        dp, dr = self.sample()
        return pos + dp, _rotvec_to_matrix(dr) @ rot

    def apply_pose7(self, poses):
        """poses (n, B*7) numpy, blocks of pos + xyzw quaternion -> noisy copy"""
        dp, dr = self.sample()
        P = poses.reshape(poses.shape[0], -1, 7).astype(np.float64).copy()
        P[..., :3] += dp
        q = _qmul(_matrix_to_quat_xyzw(_rotvec_to_matrix(dr)), P[..., 3:])
        P[..., 3:] = q / np.linalg.norm(q, axis=-1, keepdims=True)
        return P.reshape(poses.shape).astype(poses.dtype)


def parse(spec):
    """'bias_mm,bias_deg,white_mm,white_deg' -> kwargs"""
    b, bd, w, wd = (float(x) for x in spec.split(","))
    return dict(bias_mm=b, bias_deg=bd, white_mm=w, white_deg=wd)
