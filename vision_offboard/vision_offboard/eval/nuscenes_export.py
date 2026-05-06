from __future__ import annotations

import os
from typing import Dict, List, Tuple

import numpy as np

from vision_offboard.common.io import load_pkl, save_json


def yaw_to_quat_wxyz(yaw: float) -> List[float]:
    half = 0.5 * float(yaw)
    return [float(np.cos(half)), 0.0, 0.0, float(np.sin(half))]


def infer_split_from_path(path: str) -> str:
    name = os.path.basename(path).lower()
    if "train" in name:
        return "train"
    if "test" in name:
        return "test"
    return "val"


def split_to_eval_set(split: str, nusc_version: str) -> str:
    s = split.lower().strip()
    if nusc_version == "v1.0-mini":
        return "mini_train" if s == "train" else "mini_val"
    if s == "train":
        return "train"
    if s == "test":
        return "test"
    return "val"


def load_scene_frame_to_token(infos_path: str) -> Dict[Tuple[str, int], str]:
    infos = load_pkl(infos_path)
    out = {}
    if not isinstance(infos, list):
        return out
    for it in infos:
        scene = str(it.get("scene_id", ""))
        frame = int(it.get("frame_id", -1))
        token = str(it.get("source_token", "")).strip()
        if token:
            out[(scene, frame)] = token
    return out


def resolve_token(scene_id: str, frame_id: int, token_map: Dict[Tuple[str, int], str]) -> str:
    return token_map.get((str(scene_id), int(frame_id)), f"{scene_id}_{int(frame_id):06d}")


def default_attribute_name(cls_name: str, speed: float) -> str:
    c = cls_name.lower()
    moving = speed > 0.5
    if "pedestrian" in c:
        return "pedestrian.moving" if moving else "pedestrian.standing"
    if "bicycle" in c or "motorcycle" in c:
        return "cycle.with_rider" if moving else "cycle.without_rider"
    if "traffic_cone" in c:
        return ""
    if "barrier" in c:
        return ""
    return "vehicle.moving" if moving else "vehicle.stopped"


def export_detection_json(
    frames: List[Dict],
    class_names: List[str],
    token_map: Dict[Tuple[str, int], str],
    out_path: str,
) -> Dict:
    results: Dict[str, List[Dict]] = {}
    for fr in frames:
        scene_id = str(fr["scene_id"])
        frame_id = int(fr["frame_id"])
        token = resolve_token(scene_id, frame_id, token_map)
        boxes = np.asarray(fr.get("boxes_3d", []), dtype=np.float32)
        scores = np.asarray(fr.get("scores", []), dtype=np.float32)
        labels = np.asarray(fr.get("labels", []), dtype=np.int32)
        sample_results = []
        for i in range(boxes.shape[0]):
            b = boxes[i]
            label_idx = int(labels[i]) if i < labels.shape[0] else -1
            cls = class_names[label_idx] if 0 <= label_idx < len(class_names) else "car"
            vel = [float(b[7]), float(b[8])]
            speed = float(np.linalg.norm(np.asarray(vel, dtype=np.float32)))
            sample_results.append(
                {
                    "sample_token": token,
                    "translation": [float(b[0]), float(b[1]), float(b[2])],
                    "size": [float(b[3]), float(b[4]), float(b[5])],
                    "rotation": yaw_to_quat_wxyz(float(b[6])),
                    "velocity": vel,
                    "detection_name": cls,
                    "detection_score": float(scores[i]) if i < scores.shape[0] else 0.0,
                    "attribute_name": default_attribute_name(cls, speed),
                }
            )
        results[token] = sample_results
    payload = {
        "meta": {
            "use_camera": True,
            "use_lidar": False,
            "use_radar": False,
            "use_map": False,
            "use_external": False,
        },
        "results": results,
    }
    save_json(payload, out_path)
    return payload


def export_tracking_json(
    frames: List[Dict],
    class_names: List[str],
    token_map: Dict[Tuple[str, int], str],
    out_path: str,
) -> Dict:
    results: Dict[str, List[Dict]] = {}
    for fr in frames:
        scene_id = str(fr["scene_id"])
        frame_id = int(fr["frame_id"])
        token = resolve_token(scene_id, frame_id, token_map)
        boxes = np.asarray(fr.get("boxes_3d", []), dtype=np.float32)
        scores = np.asarray(fr.get("scores", []), dtype=np.float32)
        labels = np.asarray(fr.get("labels", []), dtype=np.int32)
        obj_ids = np.asarray(fr.get("obj_ids", np.full((boxes.shape[0],), -1, dtype=np.int64)), dtype=np.int64)
        sample_results = []
        for i in range(boxes.shape[0]):
            b = boxes[i]
            label_idx = int(labels[i]) if i < labels.shape[0] else -1
            cls = class_names[label_idx] if 0 <= label_idx < len(class_names) else "car"
            tid = int(obj_ids[i]) if i < obj_ids.shape[0] else -1
            sample_results.append(
                {
                    "sample_token": token,
                    "translation": [float(b[0]), float(b[1]), float(b[2])],
                    "size": [float(b[3]), float(b[4]), float(b[5])],
                    "rotation": yaw_to_quat_wxyz(float(b[6])),
                    "velocity": [float(b[7]), float(b[8])],
                    "tracking_id": str(tid if tid >= 0 else f"tmp_{scene_id}_{frame_id}_{i}"),
                    "tracking_name": cls,
                    "tracking_score": float(scores[i]) if i < scores.shape[0] else 0.0,
                }
            )
        results[token] = sample_results
    payload = {
        "meta": {
            "use_camera": True,
            "use_lidar": False,
            "use_radar": False,
            "use_map": False,
            "use_external": False,
        },
        "results": results,
    }
    save_json(payload, out_path)
    return payload
