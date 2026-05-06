from __future__ import annotations

import os
from typing import Dict, Iterable, List

import numpy as np
import yaml

from vision_offboard.common.box_ops import wrap_yaw
from vision_offboard.common.io import load_pkl


def load_det_class_names(root: str, det_cfg_path: str) -> List[str]:
    cfg_path = det_cfg_path if os.path.isabs(det_cfg_path) else os.path.join(root, det_cfg_path)
    with open(cfg_path, "r", encoding="utf-8") as f:
        det_cfg = yaml.safe_load(f) or {}

    config_rel = str(det_cfg.get("CONFIG_PATH", "")).strip()
    third_party_root = str(det_cfg.get("THIRD_PARTY_ROOT", "./third_party/BEVFormer")).strip()
    if not os.path.isabs(third_party_root):
        third_party_root = os.path.join(root, third_party_root)
    if not config_rel:
        raise ValueError(f"CONFIG_PATH missing in det cfg: {cfg_path}")
    config_path = config_rel if os.path.isabs(config_rel) else os.path.join(third_party_root, config_rel)

    config_loader = None
    try:
        from mmcv import Config as MMCVConfig

        config_loader = MMCVConfig
    except Exception:
        config_loader = None

    if config_loader is None:
        from mmengine.config import Config as MMEngineConfig

        config_loader = MMEngineConfig

    mmcfg = config_loader.fromfile(config_path)
    class_names = list(getattr(mmcfg, "class_names", []))
    if not class_names:
        raise ValueError(f"class_names missing in {config_path}")
    return [str(x) for x in class_names]


def _pack_gt_box(box7: np.ndarray, vel2: np.ndarray) -> np.ndarray:
    out = np.zeros((9,), dtype=np.float32)
    out[:7] = np.asarray(box7, dtype=np.float32)[:7]
    if vel2 is not None:
        vel = np.asarray(vel2, dtype=np.float32).reshape(-1)
        out[7] = 0.0 if vel.shape[0] < 1 or not np.isfinite(vel[0]) else float(vel[0])
        out[8] = 0.0 if vel.shape[0] < 2 or not np.isfinite(vel[1]) else float(vel[1])
    return out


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
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = np.asarray(rot, dtype=np.float32)
    T[:3, 3] = np.asarray(trans, dtype=np.float32).reshape(3)
    return T


def yaw_from_rotmat(rot: np.ndarray) -> float:
    return float(np.arctan2(float(rot[1, 0]), float(rot[0, 0])))


def gt_box_lidar_to_global(box9: np.ndarray, lidar2ego: np.ndarray, ego2global: np.ndarray) -> np.ndarray:
    out = np.asarray(box9, dtype=np.float32).copy()
    T = ego2global @ lidar2ego
    xyz1 = np.concatenate([out[:3], np.ones((1,), dtype=np.float32)], axis=0)
    out[:3] = (T @ xyz1)[:3]
    yaw_offset = yaw_from_rotmat(T[:3, :3])
    out[6] = wrap_yaw(np.array([out[6] + yaw_offset], dtype=np.float32))[0]
    out[7:9] = (T[:2, :2] @ out[7:9].reshape(2, 1)).reshape(2)
    return out


def temporal_infos_to_gt_frames(raw_infos: Iterable[Dict], class_names: List[str]) -> List[Dict]:
    label_map = {name: idx for idx, name in enumerate(class_names)}
    frames = []
    for info in raw_infos:
        scene_id = str(info.get("scene_token", info.get("scene_id", "")))
        frame_id = int(info.get("frame_idx", info.get("frame_id", 0)))
        gt_boxes = np.asarray(info.get("gt_boxes", []), dtype=np.float32)
        gt_names = np.asarray(info.get("gt_names", []))
        gt_vel = np.asarray(info.get("gt_velocity", np.zeros((gt_boxes.shape[0], 2), dtype=np.float32)), dtype=np.float32)
        lidar2ego = build_se3(
            quat_wxyz_to_rotmat(np.asarray(info.get("lidar2ego_rotation", [1, 0, 0, 0]), dtype=np.float32)),
            np.asarray(info.get("lidar2ego_translation", [0, 0, 0]), dtype=np.float32),
        )
        ego2global = build_se3(
            quat_wxyz_to_rotmat(np.asarray(info.get("ego2global_rotation", [1, 0, 0, 0]), dtype=np.float32)),
            np.asarray(info.get("ego2global_translation", [0, 0, 0]), dtype=np.float32),
        )

        boxes_out = []
        labels_out = []
        for i in range(gt_boxes.shape[0]):
            name = str(gt_names[i])
            if name not in label_map:
                continue
            box9 = _pack_gt_box(gt_boxes[i], gt_vel[i] if i < gt_vel.shape[0] else None)
            boxes_out.append(gt_box_lidar_to_global(box9, lidar2ego=lidar2ego, ego2global=ego2global))
            labels_out.append(label_map[name])

        frames.append(
            {
                "scene_id": scene_id,
                "frame_id": frame_id,
                "boxes_3d": np.asarray(boxes_out, dtype=np.float32).reshape(-1, 9) if boxes_out else np.zeros((0, 9), dtype=np.float32),
                "labels": np.asarray(labels_out, dtype=np.int32),
            }
        )
    return sorted(frames, key=lambda x: (x["scene_id"], x["frame_id"]))


def load_gt_frames(raw_or_path, root: str, det_cfg_path: str) -> List[Dict]:
    raw = load_pkl(raw_or_path) if isinstance(raw_or_path, str) else raw_or_path
    class_names = load_det_class_names(root=root, det_cfg_path=det_cfg_path)

    if isinstance(raw, dict) and "infos" in raw:
        return temporal_infos_to_gt_frames(raw["infos"], class_names)
    if isinstance(raw, list):
        if not raw:
            return []
        first = raw[0]
        if isinstance(first, dict) and "gt_boxes" in first and "gt_names" in first:
            return temporal_infos_to_gt_frames(raw, class_names)
        return raw
    raise TypeError(f"Unsupported GT payload type: {type(raw)}")
