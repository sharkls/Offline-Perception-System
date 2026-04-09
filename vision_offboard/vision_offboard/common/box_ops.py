from __future__ import annotations

import numpy as np


def wrap_yaw(yaw: np.ndarray) -> np.ndarray:
    return (yaw + np.pi) % (2 * np.pi) - np.pi


def _to_2d_boxes(boxes: np.ndarray) -> tuple:
    arr = np.asarray(boxes, dtype=np.float32)
    squeeze = False
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
        squeeze = True
    if arr.ndim != 2 or arr.shape[1] < 7:
        raise ValueError(f"boxes must be [N,>=7] or [>=7], got {arr.shape}")
    return arr, squeeze


def transform_global_to_ego(boxes_global: np.ndarray, ego_pose: np.ndarray) -> np.ndarray:
    boxes, squeeze = _to_2d_boxes(boxes_global)
    pose = np.asarray(ego_pose, dtype=np.float32)
    if pose.shape != (4, 4):
        raise ValueError(f"ego_pose must be [4,4], got {pose.shape}")
    inv_pose = np.linalg.inv(pose)
    out = boxes.copy()
    xyz1 = np.concatenate([boxes[:, :3], np.ones((boxes.shape[0], 1), dtype=np.float32)], axis=1)
    out[:, :3] = (xyz1 @ inv_pose.T)[:, :3]
    yaw_offset = np.arctan2(inv_pose[1, 0], inv_pose[0, 0])
    out[:, 6] = wrap_yaw(out[:, 6] + yaw_offset)
    return out[0] if squeeze else out


def transform_ego_to_global(boxes_ego: np.ndarray, ego_pose: np.ndarray) -> np.ndarray:
    boxes, squeeze = _to_2d_boxes(boxes_ego)
    pose = np.asarray(ego_pose, dtype=np.float32)
    if pose.shape != (4, 4):
        raise ValueError(f"ego_pose must be [4,4], got {pose.shape}")
    out = boxes.copy()
    xyz1 = np.concatenate([boxes[:, :3], np.ones((boxes.shape[0], 1), dtype=np.float32)], axis=1)
    out[:, :3] = (xyz1 @ pose.T)[:, :3]
    yaw_offset = np.arctan2(pose[1, 0], pose[0, 0])
    out[:, 6] = wrap_yaw(out[:, 6] + yaw_offset)
    return out[0] if squeeze else out


def bev_iou_approx_xywh(a: np.ndarray, b: np.ndarray) -> float:
    # Approximate IoU in BEV using axis-aligned boxes from (x,y,w,l)
    ax1, ay1 = a[0] - a[3] / 2.0, a[1] - a[4] / 2.0
    ax2, ay2 = a[0] + a[3] / 2.0, a[1] + a[4] / 2.0

    bx1, by1 = b[0] - b[3] / 2.0, b[1] - b[4] / 2.0
    bx2, by2 = b[0] + b[3] / 2.0, b[1] + b[4] / 2.0

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter + 1e-6
    return float(inter / union)
