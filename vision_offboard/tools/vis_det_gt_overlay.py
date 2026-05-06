#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from vision_offboard.common.io import load_pkl


def quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float32).reshape(-1)
    if q.shape[0] != 4:
        raise ValueError(f"Quaternion must be [4], got {q.shape}")
    w, x, y, z = q
    n = float(np.linalg.norm(q))
    if n < 1e-8:
        return np.eye(3, dtype=np.float32)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def build_se3(rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    t = np.eye(4, dtype=np.float32)
    t[:3, :3] = np.asarray(rot, dtype=np.float32)
    t[:3, 3] = np.asarray(trans, dtype=np.float32).reshape(3)
    return t


def yaw_from_rotmat(rot: np.ndarray) -> float:
    return float(np.arctan2(float(rot[1, 0]), float(rot[0, 0])))


def wrap_yaw(yaw: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(yaw), np.cos(yaw)).astype(np.float32)


def gt_lidar_to_global(info: Dict) -> Tuple[np.ndarray, np.ndarray]:
    gt_boxes = np.asarray(info.get("gt_boxes", []), dtype=np.float32)
    gt_vel = np.asarray(info.get("gt_velocity", np.zeros((gt_boxes.shape[0], 2), dtype=np.float32)), dtype=np.float32)
    if gt_boxes.size == 0:
        return np.zeros((0, 9), dtype=np.float32), np.zeros((0,), dtype=np.int32)

    lidar2ego = build_se3(
        quat_wxyz_to_rotmat(np.asarray(info.get("lidar2ego_rotation", [1, 0, 0, 0]), dtype=np.float32)),
        np.asarray(info.get("lidar2ego_translation", [0, 0, 0]), dtype=np.float32),
    )
    ego2global = build_se3(
        quat_wxyz_to_rotmat(np.asarray(info.get("ego2global_rotation", [1, 0, 0, 0]), dtype=np.float32)),
        np.asarray(info.get("ego2global_translation", [0, 0, 0]), dtype=np.float32),
    )
    t = ego2global @ lidar2ego
    yaw_offset = yaw_from_rotmat(t[:3, :3])

    out = np.zeros((gt_boxes.shape[0], 9), dtype=np.float32)
    out[:, :7] = gt_boxes[:, :7]
    if gt_vel.shape[0] == gt_boxes.shape[0]:
        out[:, 7:9] = np.nan_to_num(gt_vel[:, :2], nan=0.0, posinf=0.0, neginf=0.0)

    xyz1 = np.concatenate([out[:, :3], np.ones((out.shape[0], 1), dtype=np.float32)], axis=1)
    out[:, :3] = (t @ xyz1.T).T[:, :3]
    out[:, 6] = wrap_yaw(out[:, 6] + yaw_offset)
    out[:, 7:9] = (t[:2, :2] @ out[:, 7:9].T).T

    labels = np.arange(out.shape[0], dtype=np.int32)
    return out, labels


def to_ego(boxes_global: np.ndarray, ego_pose_global_from_ego: np.ndarray) -> np.ndarray:
    if boxes_global.size == 0:
        return boxes_global.reshape(0, 9)
    pose = np.asarray(ego_pose_global_from_ego, dtype=np.float32)
    r = pose[:3, :3]
    t = pose[:3, 3]
    rg = r.T
    xyz = boxes_global[:, :3]
    xyz_ego = (rg @ (xyz - t).T).T

    yaw_pose = yaw_from_rotmat(r)
    yaw = wrap_yaw(boxes_global[:, 6] - yaw_pose)

    out = boxes_global.copy()
    out[:, :3] = xyz_ego
    out[:, 6] = yaw
    out[:, 7:9] = (rg[:2, :2] @ boxes_global[:, 7:9].T).T
    return out


def corners_xy(boxes: np.ndarray) -> List[np.ndarray]:
    if boxes.size == 0:
        return []
    res: List[np.ndarray] = []
    for b in boxes:
        x, y, _, dx, dy, _, yaw = [float(v) for v in b[:7]]
        c, s = np.cos(yaw), np.sin(yaw)
        rot = np.array([[c, -s], [s, c]], dtype=np.float32)
        local = np.array(
            [
                [dx / 2, dy / 2],
                [dx / 2, -dy / 2],
                [-dx / 2, -dy / 2],
                [-dx / 2, dy / 2],
            ],
            dtype=np.float32,
        )
        pts = (rot @ local.T).T
        pts[:, 0] += x
        pts[:, 1] += y
        res.append(pts)
    return res


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Overlay GT and Pred BEV boxes into one image")
    p.add_argument("--det", default="vision_offboard/data/det/det_val.pkl", help="Detection pkl path")
    p.add_argument("--infos", default="vision_offboard/data/infos/val_infos.pkl", help="Preprocessed infos pkl path")
    p.add_argument(
        "--raw-temporal",
        default="vision_offboard/data/raw/nuscenes-mini/nuscenes_infos_temporal_val.pkl",
        help="Temporal raw infos path (with GT)",
    )
    p.add_argument("--frame-idx", type=int, default=0, help="Index within det pkl list")
    p.add_argument("--score-thr", type=float, default=0.30, help="Score threshold for predicted boxes")
    p.add_argument("--range", type=float, default=60.0, help="BEV half range in meters")
    p.add_argument("--out", default="vision_offboard/data/vis/bevformer_val_frame0_gt_pred_overlay.png", help="Output png path")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    det_frames = load_pkl(args.det)
    infos = load_pkl(args.infos)
    raw = load_pkl(args.raw_temporal)
    raw_infos = raw["infos"] if isinstance(raw, dict) and "infos" in raw else raw

    if not (0 <= args.frame_idx < len(det_frames)):
        raise IndexError(f"frame_idx out of range: {args.frame_idx}, len={len(det_frames)}")

    det = det_frames[args.frame_idx]
    key = (str(det.get("scene_id", "")), int(det.get("frame_id", 0)))

    pre_map = {(str(x.get("scene_id", "")), int(x.get("frame_id", 0))): x for x in infos}
    if key not in pre_map:
        raise KeyError(f"Cannot find frame in infos by scene/frame: {key}")

    src_token = str(pre_map[key].get("source_token", ""))
    raw_map = {str(x.get("token", "")): x for x in raw_infos}
    if src_token not in raw_map:
        raise KeyError(f"Cannot map source_token to raw temporal info: {src_token}")

    raw_info = raw_map[src_token]

    pred_boxes_global = np.asarray(det.get("boxes_3d", np.zeros((0, 9), dtype=np.float32)), dtype=np.float32)
    pred_scores = np.asarray(det.get("scores", np.zeros((pred_boxes_global.shape[0],), dtype=np.float32)), dtype=np.float32)
    keep = pred_scores >= float(args.score_thr)
    pred_boxes_global = pred_boxes_global[keep]

    gt_boxes_global, _ = gt_lidar_to_global(raw_info)

    ego_pose = np.asarray(det.get("ego_pose", np.eye(4, dtype=np.float32)), dtype=np.float32)
    pred_ego = to_ego(pred_boxes_global, ego_pose)
    gt_ego = to_ego(gt_boxes_global, ego_pose)

    fig, ax = plt.subplots(figsize=(8, 8), dpi=160)
    ax.set_facecolor("#050b16")
    fig.patch.set_facecolor("#050b16")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.25, color="#6f7b95")

    gt_polys = corners_xy(gt_ego)
    pred_polys = corners_xy(pred_ego)

    for poly in gt_polys:
        ax.add_patch(Polygon(poly, closed=True, fill=False, edgecolor="#22c55e", linewidth=1.2, alpha=0.9))
    for poly in pred_polys:
        ax.add_patch(Polygon(poly, closed=True, fill=False, edgecolor="#ef4444", linewidth=1.0, alpha=0.75))

    ax.scatter(0.0, 0.0, s=20, c="#22d3ee", marker="x", linewidths=1.0)

    r = float(args.range)
    ax.set_xlim(-r, r)
    ax.set_ylim(-r, r)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X (m, ego)", color="#cbd5e1")
    ax.set_ylabel("Y (m, ego)", color="#cbd5e1")
    ax.tick_params(colors="#94a3b8")

    title = (
        f"GT vs Pred Overlay | idx={args.frame_idx} | "
        f"scene={det.get('scene_id')} frame={det.get('frame_id')} | "
        f"GT={len(gt_polys)} Pred(score>={args.score_thr:.2f})={len(pred_polys)}"
    )
    ax.set_title(title, color="#e2e8f0", fontsize=9)

    from matplotlib.lines import Line2D

    legend = [
        Line2D([0], [0], color="#22c55e", lw=2, label="GT"),
        Line2D([0], [0], color="#ef4444", lw=2, label="Pred"),
    ]
    leg = ax.legend(handles=legend, loc="upper right", framealpha=0.25)
    for text in leg.get_texts():
        text.set_color("#e2e8f0")

    out = args.out
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)

    print(f"saved: {out}")
    print(f"frame key: {key}")
    print(f"source_token: {src_token}")
    print(f"gt boxes: {gt_boxes_global.shape[0]}")
    print(f"pred boxes kept: {pred_boxes_global.shape[0]} / {len(det.get('boxes_3d', []))}")


if __name__ == "__main__":
    main()
