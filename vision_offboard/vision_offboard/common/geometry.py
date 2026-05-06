from __future__ import annotations

import numpy as np

from vision_offboard.common.box_ops import wrap_yaw


def yaw_to_rotmat(yaw: float) -> np.ndarray:
    c = float(np.cos(yaw))
    s = float(np.sin(yaw))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def build_se3(rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    out = np.eye(4, dtype=np.float32)
    out[:3, :3] = np.asarray(rot, dtype=np.float32)
    out[:3, 3] = np.asarray(trans, dtype=np.float32).reshape(3)
    return out


def invert_se3(T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=np.float32)
    R = T[:3, :3]
    t = T[:3, 3]
    out = np.eye(4, dtype=np.float32)
    out[:3, :3] = R.T
    out[:3, 3] = -(R.T @ t)
    return out


def transform_points(points_xyz: np.ndarray, T: np.ndarray) -> np.ndarray:
    pts = np.asarray(points_xyz, dtype=np.float32)
    ones = np.ones((pts.shape[0], 1), dtype=np.float32)
    xyz1 = np.concatenate([pts, ones], axis=1)
    out = (np.asarray(T, dtype=np.float32) @ xyz1.T).T
    return out[:, :3]


def transform_box9(box: np.ndarray, T: np.ndarray) -> np.ndarray:
    b = np.asarray(box, dtype=np.float32).copy().reshape(-1)
    if b.shape[0] != 9:
        raise ValueError(f"box must be [9], got {b.shape}")
    xyz1 = np.array([b[0], b[1], b[2], 1.0], dtype=np.float32)
    out_xyz = (np.asarray(T, dtype=np.float32) @ xyz1)[:3]
    yaw_offset = float(np.arctan2(float(T[1, 0]), float(T[0, 0])))
    b[0:3] = out_xyz
    b[6] = wrap_yaw(np.array([b[6] + yaw_offset], dtype=np.float32))[0]
    b[7:9] = (np.asarray(T, dtype=np.float32)[:2, :2] @ b[7:9].reshape(2, 1)).reshape(2)
    return b
