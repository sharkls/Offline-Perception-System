#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List

import numpy as np
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PKG_ROOT = os.path.join(ROOT)
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)

from vision_offboard.common.io import load_pkl, save_pkl
from vision_offboard.common.runtime import resolve_work_root, write_artifact_meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", default="configs/dataset/nuscenes_6cam.yaml")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--mock", action="store_true", help="Generate synthetic infos for smoke test")
    parser.add_argument("--input-infos", default="", help="Optional existing infos pkl path for non-mock mode")
    parser.add_argument("--out-root", default="", help="Optional run root. Defaults to repo root.")
    return parser.parse_args()


def gen_mock_infos(split: str, cameras: List[str]) -> List[Dict]:
    infos = []
    scene_count = 2 if split != "test" else 1
    frames_per_scene = 8
    ts_base = 1_700_000_000_000_000

    for s in range(scene_count):
        scene = f"scene_{split}_{s:03d}"
        for f in range(frames_per_scene):
            info = {
                "scene_id": scene,
                "frame_id": f,
                "timestamp": ts_base + s * 1_000_000 + f * 100_000,
                "is_first_frame_of_scene": f == 0,
                "ego_pose": np.eye(4, dtype=np.float32),
                "cam_intrinsics": {k: np.eye(3, dtype=np.float32) for k in cameras},
                "cam_extrinsics": {k: np.eye(4, dtype=np.float32) for k in cameras},
                "image_paths": {k: f"mock://{scene}/{f:03d}/{k}.jpg" for k in cameras},
            }
            infos.append(info)
    return infos


def quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float32).reshape(-1)
    if q.shape[0] != 4:
        raise ValueError(f"Quaternion must be [4], got shape={q.shape}")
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
    t = np.asarray(trans, dtype=np.float32).reshape(-1)
    if t.shape[0] != 3:
        raise ValueError(f"Translation must be [3], got shape={t.shape}")
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = np.asarray(rot, dtype=np.float32)
    T[:3, 3] = t
    return T


def nuscenes_cam_lidar2img(cam_info: Dict) -> np.ndarray:
    # Keep the same convention as BEVFormer CustomNuScenesDataset.get_data_info.
    sensor2lidar_r = np.asarray(cam_info["sensor2lidar_rotation"], dtype=np.float32)
    sensor2lidar_t = np.asarray(cam_info["sensor2lidar_translation"], dtype=np.float32)
    intrinsic = np.asarray(cam_info["cam_intrinsic"], dtype=np.float32)

    lidar2cam_r = np.linalg.inv(sensor2lidar_r)
    lidar2cam_t = sensor2lidar_t @ lidar2cam_r.T
    lidar2cam_rt = np.eye(4, dtype=np.float32)
    lidar2cam_rt[:3, :3] = lidar2cam_r.T
    lidar2cam_rt[3, :3] = -lidar2cam_t

    viewpad = np.eye(4, dtype=np.float32)
    viewpad[: intrinsic.shape[0], : intrinsic.shape[1]] = intrinsic
    lidar2img_rt = viewpad @ lidar2cam_rt.T
    return lidar2img_rt.astype(np.float32)


def convert_bevformer_temporal_infos(raw_infos: List[Dict], cameras: List[str]) -> List[Dict]:
    out = []
    for it in raw_infos:
        scene_id = str(it["scene_token"])
        frame_id = int(it.get("frame_idx", 0))
        is_first = frame_id == 0 or str(it.get("prev", "")) == ""
        timestamp = int(it["timestamp"])

        ego_rot = quat_wxyz_to_rotmat(np.asarray(it["ego2global_rotation"], dtype=np.float32))
        ego_trans = np.asarray(it["ego2global_translation"], dtype=np.float32)
        ego_pose = build_se3(ego_rot, ego_trans)

        cam_pack = it["cams"]
        cam_names = [c for c in cameras if c in cam_pack] if cameras else list(cam_pack.keys())

        cam_intrinsics = {}
        cam_extrinsics = {}
        image_paths = {}
        lidar2img = {}

        for cam in cam_names:
            c = cam_pack[cam]
            k = np.asarray(c["cam_intrinsic"], dtype=np.float32)
            cam_intrinsics[cam] = k
            image_paths[cam] = str(c["data_path"])

            sensor2ego_r = quat_wxyz_to_rotmat(np.asarray(c["sensor2ego_rotation"], dtype=np.float32))
            sensor2ego_t = np.asarray(c["sensor2ego_translation"], dtype=np.float32)
            sensor2ego = build_se3(sensor2ego_r, sensor2ego_t)
            ego2sensor = np.linalg.inv(sensor2ego).astype(np.float32)
            cam_extrinsics[cam] = ego2sensor

            lidar2img[cam] = nuscenes_cam_lidar2img(c)

        out.append(
            {
                "scene_id": scene_id,
                "frame_id": frame_id,
                "timestamp": timestamp,
                "is_first_frame_of_scene": is_first,
                "ego_pose": ego_pose,
                "cam_intrinsics": cam_intrinsics,
                "cam_extrinsics": cam_extrinsics,
                "image_paths": image_paths,
                "camera_order": cam_names,
                "lidar2img": lidar2img,
                "source_token": str(it.get("token", "")),
            }
        )
    return sorted(out, key=lambda x: (x["scene_id"], int(x["frame_id"])))


def load_and_normalize_infos(path: str, cameras: List[str]) -> List[Dict]:
    raw = load_pkl(path)
    if isinstance(raw, dict) and "infos" in raw:
        return convert_bevformer_temporal_infos(raw_infos=raw["infos"], cameras=cameras)
    if isinstance(raw, list):
        if len(raw) == 0:
            return []
        first = raw[0]
        if isinstance(first, dict) and "cams" in first and "scene_token" in first:
            return convert_bevformer_temporal_infos(raw_infos=raw, cameras=cameras)
        return sorted(raw, key=lambda x: (x["scene_id"], int(x["frame_id"])))
    raise TypeError(f"Unsupported infos data type: {type(raw)} from {path}")


def main() -> None:
    args = parse_args()
    cfg_path = os.path.join(ROOT, args.cfg) if not os.path.isabs(args.cfg) else args.cfg
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    work_root = resolve_work_root(ROOT, args.out_root)
    cameras = cfg.get("CAMERAS", [])
    out_path = os.path.join(work_root, "data", "infos", f"{args.split}_infos.pkl")

    if args.mock:
        infos = gen_mock_infos(args.split, cameras)
    else:
        in_path = args.input_infos
        if in_path and not os.path.isabs(in_path):
            in_path = os.path.join(work_root, in_path)
        if not in_path:
            in_path = os.path.join(work_root, "data", "raw", f"{args.split}_infos.pkl")
        if not os.path.exists(in_path):
            raise FileNotFoundError(
                "Non-mock preprocess requires existing infos pkl. "
                f"Tried: {in_path}. Use --input-infos <path> or --mock."
            )
        infos = load_and_normalize_infos(in_path, cameras=cameras)

    save_pkl(infos, out_path)
    meta_path = write_artifact_meta(
        artifact_path=out_path,
        tool="preprocess",
        args_dict=vars(args),
        inputs={"input_infos": "" if args.mock else (in_path or "")},
        summary={"num_infos": int(len(infos)), "mock": bool(args.mock)},
        config_path=cfg_path,
    )
    print(f"[preprocess] saved {len(infos)} infos to {out_path}")
    print(f"[preprocess] metadata saved to {meta_path}")


if __name__ == "__main__":
    main()
