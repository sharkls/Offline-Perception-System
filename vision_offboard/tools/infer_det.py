#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import importlib
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vision_offboard.common.box_ops import transform_ego_to_global, wrap_yaw
from vision_offboard.common.io import load_pkl, save_pkl
from vision_offboard.common.schema import FrameDet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", default="configs/det/bevformer_base.yaml")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--backend", default="mock", choices=["mock", "bevformer"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--allow-mock-fallback", action="store_true")
    parser.add_argument("--mock", action="store_true", help="Deprecated alias for --backend mock")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0, help="Optional limit for quick debug runs")
    parser.add_argument("--resume", action="store_true", help="Append to existing output file if present")
    parser.add_argument("--save-every", type=int, default=20, help="Incremental save cadence; 0 disables periodic saves")
    return parser.parse_args()


def stable_sort_infos(infos: List[Dict]) -> List[Dict]:
    return sorted(infos, key=lambda x: (x["scene_id"], int(x["frame_id"])))


def mock_detector(info: Dict) -> Dict[str, np.ndarray]:
    # deterministic pseudo detections for smoke test
    seed = abs(hash((info["scene_id"], int(info["frame_id"])))) % (2**32)
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 4))
    boxes = np.zeros((n, 9), dtype=np.float32)
    boxes[:, 0] = rng.uniform(-30, 30, size=n)
    boxes[:, 1] = rng.uniform(-30, 30, size=n)
    boxes[:, 2] = rng.uniform(-1, 3, size=n)
    boxes[:, 3] = rng.uniform(1.5, 5.0, size=n)
    boxes[:, 4] = rng.uniform(1.2, 2.5, size=n)
    boxes[:, 5] = rng.uniform(1.2, 2.5, size=n)
    boxes[:, 6] = rng.uniform(-np.pi, np.pi, size=n)
    boxes[:, 7] = rng.uniform(-2, 2, size=n)
    boxes[:, 8] = rng.uniform(-2, 2, size=n)
    scores = rng.uniform(0.3, 0.95, size=n).astype(np.float32)
    labels = rng.integers(0, 3, size=n, dtype=np.int32)
    return {"boxes_3d": boxes, "scores": scores, "labels": labels}


def normalize_precomputed_frame(frame: Dict) -> Dict[str, np.ndarray]:
    return {
        "boxes_3d": np.asarray(frame.get("boxes_3d", np.zeros((0, 9), dtype=np.float32)), dtype=np.float32),
        "scores": np.asarray(
            frame.get("scores", frame.get("scores_3d", np.zeros((0,), dtype=np.float32))),
            dtype=np.float32,
        ),
        "labels": np.asarray(
            frame.get("labels", frame.get("labels_3d", np.zeros((0,), dtype=np.int32))),
            dtype=np.int32,
        ),
    }


def build_precomputed_index(path: str) -> Dict[Tuple[str, int], Dict[str, np.ndarray]]:
    raw = load_pkl(path)
    if not isinstance(raw, list):
        raise TypeError(f"PRECOMPUTED_DET_PKL must be list[frame_dict], got {type(raw)}")
    out: Dict[Tuple[str, int], Dict[str, np.ndarray]] = {}
    for fr in raw:
        key = (str(fr["scene_id"]), int(fr["frame_id"]))
        out[key] = normalize_precomputed_frame(fr)
    return out


def resolve_third_party_root(cfg: Dict) -> str:
    third_party_root = str(cfg.get("THIRD_PARTY_ROOT", "./third_party/BEVFormer")).strip()
    if not os.path.isabs(third_party_root):
        third_party_root = os.path.join(ROOT, third_party_root)
    return os.path.abspath(third_party_root)


def resolve_bevformer_paths(cfg: Dict) -> Tuple[str, str, str]:
    third_party_root = resolve_third_party_root(cfg)
    config_rel = str(cfg.get("CONFIG_PATH", "")).strip()
    ckpt_rel = str(cfg.get("CKPT_PATH", "")).strip()
    if not config_rel or not ckpt_rel:
        raise ValueError("Missing CONFIG_PATH/CKPT_PATH.")
    config_path = config_rel if os.path.isabs(config_rel) else os.path.join(third_party_root, config_rel)
    ckpt_path = ckpt_rel if os.path.isabs(ckpt_rel) else os.path.join(third_party_root, ckpt_rel)
    return third_party_root, os.path.abspath(config_path), os.path.abspath(ckpt_path)


def load_precomputed_if_any(cfg: Dict) -> Optional[Dict[Tuple[str, int], Dict[str, np.ndarray]]]:
    precomputed_rel = str(cfg.get("PRECOMPUTED_DET_PKL", "")).strip()
    if precomputed_rel:
        precomputed_path = precomputed_rel if os.path.isabs(precomputed_rel) else os.path.join(ROOT, precomputed_rel)
        if not os.path.exists(precomputed_path):
            raise FileNotFoundError(f"PRECOMPUTED_DET_PKL not found: {precomputed_path}")
        return build_precomputed_index(precomputed_path)
    return None


def rotmat_to_quat_wxyz(rot: np.ndarray) -> np.ndarray:
    m = np.asarray(rot, dtype=np.float64)
    t = float(np.trace(m))
    if t > 0.0:
        s = np.sqrt(t + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif (m[0, 0] > m[1, 1]) and (m[0, 0] > m[2, 2]):
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float32)
    q /= np.linalg.norm(q) + 1e-6
    return q


def yaw_from_rotmat(rot: np.ndarray) -> float:
    return float(np.arctan2(float(rot[1, 0]), float(rot[0, 0])))


def build_can_bus(ego_pose: np.ndarray) -> np.ndarray:
    pose = np.asarray(ego_pose, dtype=np.float32)
    can_bus = np.zeros((18,), dtype=np.float32)
    can_bus[:3] = pose[:3, 3]
    can_bus[3:7] = rotmat_to_quat_wxyz(pose[:3, :3])
    yaw = yaw_from_rotmat(pose[:3, :3])
    patch_angle = float(np.degrees(yaw))
    if patch_angle < 0:
        patch_angle += 360.0
    can_bus[-2] = float(np.radians(patch_angle))
    can_bus[-1] = patch_angle
    return can_bus


def camera_names_from_info(info: Dict) -> List[str]:
    if "camera_order" in info and isinstance(info["camera_order"], list) and info["camera_order"]:
        return [str(x) for x in info["camera_order"]]
    if "image_paths" in info and isinstance(info["image_paths"], dict):
        return [str(k) for k in info["image_paths"].keys()]
    if "cam_intrinsics" in info and isinstance(info["cam_intrinsics"], dict):
        return [str(k) for k in info["cam_intrinsics"].keys()]
    if "cam_extrinsics" in info and isinstance(info["cam_extrinsics"], dict):
        return [str(k) for k in info["cam_extrinsics"].keys()]
    return []


def build_camera_paths(info: Dict, camera_names: List[str]) -> List[str]:
    if "img_filename" in info and isinstance(info["img_filename"], list):
        return [str(x) for x in info["img_filename"]]
    if "image_paths" in info and isinstance(info["image_paths"], list):
        return [str(x) for x in info["image_paths"]]
    if "image_paths" in info and isinstance(info["image_paths"], dict):
        return [str(info["image_paths"][k]) for k in camera_names]
    raise KeyError("Missing image paths. Expect `image_paths` dict/list or `img_filename` list in infos.")


def to_4x4_intrinsic(k: np.ndarray) -> np.ndarray:
    arr = np.asarray(k, dtype=np.float32)
    if arr.shape == (3, 3):
        out = np.eye(4, dtype=np.float32)
        out[:3, :3] = arr
        return out
    if arr.shape == (4, 4):
        return arr.astype(np.float32)
    raise ValueError(f"Unsupported intrinsic shape: {arr.shape}")


def resolve_lidar2img(info: Dict, camera_names: List[str], cfg: Dict) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    if "lidar2img" in info:
        raw = info["lidar2img"]
        if isinstance(raw, dict):
            lidar2img = [np.asarray(raw[k], dtype=np.float32) for k in camera_names]
        else:
            lidar2img = [np.asarray(x, dtype=np.float32) for x in raw]
        lidar2cam = [x.copy() for x in lidar2img]
        cam_intrinsic = [np.eye(4, dtype=np.float32) for _ in lidar2img]
        return lidar2img, lidar2cam, cam_intrinsic

    cam_intrinsics = info.get("cam_intrinsics", {})
    cam_extrinsics = info.get("cam_extrinsics", {})
    if not isinstance(cam_intrinsics, dict) or not isinstance(cam_extrinsics, dict):
        raise KeyError("Missing `lidar2img` and cannot derive from `cam_intrinsics`/`cam_extrinsics`.")

    mode = str(cfg.get("EXTRINSIC_MODE", "ego_to_cam")).strip().lower()
    ego_pose = np.asarray(info["ego_pose"], dtype=np.float32)

    lidar2img, lidar2cam, cam_intrinsic = [], [], []
    for cam in camera_names:
        k = to_4x4_intrinsic(np.asarray(cam_intrinsics[cam], dtype=np.float32))
        ex = np.asarray(cam_extrinsics[cam], dtype=np.float32)
        if ex.shape != (4, 4):
            raise ValueError(f"cam_extrinsics[{cam}] must be [4,4], got {ex.shape}")

        if mode == "ego_to_cam":
            l2c = ex
        elif mode == "cam_to_ego":
            l2c = np.linalg.inv(ex)
        elif mode == "global_to_cam":
            l2c = ex @ ego_pose
        elif mode == "cam_to_global":
            l2c = np.linalg.inv(ex) @ ego_pose
        else:
            raise ValueError(f"Unsupported EXTRINSIC_MODE: {mode}")

        lidar2cam.append(l2c.astype(np.float32))
        cam_intrinsic.append(k)
        lidar2img.append((k @ l2c).astype(np.float32))
    return lidar2img, lidar2cam, cam_intrinsic


def ensure_box_dim9(boxes: np.ndarray) -> np.ndarray:
    arr = np.asarray(boxes, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((0, 9), dtype=np.float32)
    if arr.ndim != 2:
        arr = arr.reshape(arr.shape[0], -1)
    n, d = arr.shape
    out = np.zeros((n, 9), dtype=np.float32)
    out[:, : min(d, 9)] = arr[:, : min(d, 9)]
    out[:, 6] = wrap_yaw(out[:, 6])
    return out


def parse_bevformer_result(
    result_item: Dict,
    ego_pose: np.ndarray,
    score_thresh: float,
    max_boxes: int,
    convert_to_global: bool,
) -> Dict[str, np.ndarray]:
    pts = result_item.get("pts_bbox", result_item)
    boxes_obj = pts["boxes_3d"]
    if hasattr(boxes_obj, "tensor"):
        boxes = boxes_obj.tensor.detach().cpu().numpy()
    else:
        boxes = np.asarray(boxes_obj, dtype=np.float32)
    scores = pts["scores_3d"].detach().cpu().numpy().astype(np.float32)
    labels = pts["labels_3d"].detach().cpu().numpy().astype(np.int32)

    boxes = ensure_box_dim9(boxes)
    keep = np.where(scores >= float(score_thresh))[0]
    if keep.size > 0:
        order = np.argsort(-scores[keep])
        keep = keep[order]
    if max_boxes > 0:
        keep = keep[:max_boxes]

    boxes = boxes[keep]
    scores = scores[keep]
    labels = labels[keep]
    if convert_to_global and boxes.shape[0] > 0:
        boxes = transform_ego_to_global(boxes, np.asarray(ego_pose, dtype=np.float32))
    return {"boxes_3d": boxes, "scores": scores, "labels": labels}


class BevformerRunner:
    def __init__(self, cfg: Dict, device: str, split: str):
        from mmcv import Config
        from mmcv.parallel import collate, scatter
        from mmdet3d.apis import init_model
        from mmdet3d.core.bbox import get_box_type
        from mmdet3d.datasets import build_dataset
        from mmdet3d.datasets.pipelines import Compose
        from mmdet.datasets import replace_ImageToTensor
        import torch

        third_party_root, config_path, ckpt_path = resolve_bevformer_paths(cfg)
        if not os.path.isdir(third_party_root):
            raise FileNotFoundError(f"THIRD_PARTY_ROOT not found: {third_party_root}")
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"CONFIG_PATH not found: {config_path}")
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"CKPT_PATH not found: {ckpt_path}")

        if third_party_root not in sys.path:
            sys.path.insert(0, third_party_root)
        cfg_mmcv = Config.fromfile(config_path)
        self.import_plugins(cfg_mmcv, third_party_root, config_path)

        self.model = init_model(config_path, ckpt_path, device=device)
        self.torch = torch
        self.collate = collate
        self.scatter = scatter
        self.build_dataset = build_dataset
        self.device = next(self.model.parameters()).device
        self.model_name = self.model.__class__.__name__
        self.is_bevformerv2 = self.model_name.lower().startswith("bevformerv2")

        pipeline_cfg = copy.deepcopy(self.model.cfg.data.test.pipeline)
        pipeline_cfg = replace_ImageToTensor(pipeline_cfg)
        self.pipeline = Compose(pipeline_cfg)

        box_type_name = getattr(self.model.cfg.data.test, "box_type_3d", "LiDAR")
        box_type_3d, box_mode_3d = get_box_type(box_type_name)
        self.box_type_3d = box_type_3d
        self.box_mode_3d = box_mode_3d
        self.third_party_root = third_party_root
        self.split = split
        self.dataset = None
        self.idx_by_token: Dict[str, int] = {}
        self.idx_by_scene_frame: Dict[Tuple[str, int], int] = {}
        if self.is_bevformerv2:
            self._init_dataset_adapter(cfg)

    def _guess_nuscenes_root(self, cfg: Dict) -> Optional[str]:
        candidates = []
        cfg_root = str(cfg.get("NUSCENES_ROOT", "")).strip()
        if cfg_root:
            candidates.append(cfg_root)
        candidates.extend(
            [
                "/share/Data/nuscenes",
                os.path.join(ROOT, "data", "raw", "nuscenes"),
            ]
        )
        for cand in candidates:
            if cand and os.path.isdir(cand):
                if os.path.isdir(os.path.join(cand, "v1.0-mini")):
                    return cand
        return None

    def _resolve_ann_file(self, cfg: Dict, nuscenes_root: Optional[str]) -> Optional[str]:
        ann_override = str(cfg.get("ANN_FILE_OVERRIDE", "")).strip()
        if ann_override:
            p = ann_override if os.path.isabs(ann_override) else os.path.join(ROOT, ann_override)
            if os.path.exists(p):
                return os.path.abspath(p)
        if nuscenes_root:
            p = os.path.join(nuscenes_root, f"nuscenes_infos_temporal_{self.split}.pkl")
            if os.path.exists(p):
                return p

        ann_cfg = str(getattr(self.model.cfg.data.test, "ann_file", "")).strip()
        if ann_cfg:
            if os.path.isabs(ann_cfg) and os.path.exists(ann_cfg):
                return ann_cfg
            p = os.path.join(self.third_party_root, ann_cfg)
            if os.path.exists(p):
                return p
        return None

    def _init_dataset_adapter(self, cfg: Dict) -> None:
        test_cfg = copy.deepcopy(self.model.cfg.data.test)
        test_cfg.test_mode = True
        nuscenes_root = self._guess_nuscenes_root(cfg)
        ann_file = self._resolve_ann_file(cfg, nuscenes_root=nuscenes_root)
        if ann_file is None:
            raise FileNotFoundError(
                "Cannot resolve ann_file for BEVFormerV2 dataset adapter. "
                "Set ANN_FILE_OVERRIDE in det config or place nuscenes_infos_temporal_<split>.pkl under nuscenes root."
            )
        if nuscenes_root:
            test_cfg.data_root = nuscenes_root
        test_cfg.ann_file = ann_file
        self.dataset = self.build_dataset(test_cfg)

        for idx, sample in enumerate(self.dataset.data_infos):
            tok = str(sample.get("token", ""))
            if tok:
                self.idx_by_token[tok] = idx
            scene = str(sample.get("scene_token", ""))
            frame = int(sample.get("frame_idx", -1))
            if scene and frame >= 0:
                self.idx_by_scene_frame[(scene, frame)] = idx

    def _infer_one_v2_from_dataset(self, info: Dict, cfg: Dict) -> Dict[str, np.ndarray]:
        idx = None
        token = str(info.get("source_token", "")).strip()
        if token:
            idx = self.idx_by_token.get(token, None)
        if idx is None:
            idx = self.idx_by_scene_frame.get((str(info["scene_id"]), int(info["frame_id"])), None)
        if idx is None:
            raise KeyError(
                f"Cannot locate frame in BEVFormerV2 dataset adapter: scene={info['scene_id']} frame={info['frame_id']} token={token}"
            )

        data = self.dataset.prepare_test_data(idx)
        data = self.collate([data], samples_per_gpu=1)
        if self.device.type == "cuda":
            data = self.scatter(data, [self.device.index])[0]
        else:
            data["img_metas"] = data["img_metas"][0].data
            data["img"] = data["img"][0].data

        with self.torch.no_grad():
            result = self.model(return_loss=False, rescale=True, **data)
        score_thresh = float(cfg.get("POST", {}).get("SCORE_THRESH", 0.05))
        max_boxes = int(cfg.get("POST", {}).get("MAX_BOXES", 300))
        convert_to_global = bool(cfg.get("POST", {}).get("CONVERT_TO_GLOBAL", True))
        return parse_bevformer_result(
            result[0],
            ego_pose=np.asarray(info["ego_pose"], dtype=np.float32),
            score_thresh=score_thresh,
            max_boxes=max_boxes,
            convert_to_global=convert_to_global,
        )

    @staticmethod
    def import_plugins(cfg_mmcv, third_party_root: str, config_path: str) -> None:
        if cfg_mmcv.get("custom_imports", None):
            from mmcv.utils import import_modules_from_strings

            import_modules_from_strings(**cfg_mmcv["custom_imports"])
        if not getattr(cfg_mmcv, "plugin", False):
            return
        plugin_dir = getattr(cfg_mmcv, "plugin_dir", "")
        if plugin_dir:
            if os.path.isabs(plugin_dir):
                module_dir = os.path.relpath(plugin_dir, third_party_root)
            else:
                module_dir = plugin_dir
        else:
            module_dir = os.path.dirname(config_path)
            module_dir = os.path.relpath(module_dir, third_party_root)
        module_path = ".".join(Path(module_dir).as_posix().strip("/").split("/"))
        importlib.import_module(module_path)

    def reset_temporal(self) -> None:
        if hasattr(self.model, "prev_frame_info") and isinstance(self.model.prev_frame_info, dict):
            self.model.prev_frame_info["prev_bev"] = None
            self.model.prev_frame_info["scene_token"] = None
            self.model.prev_frame_info["prev_pos"] = 0
            self.model.prev_frame_info["prev_angle"] = 0

    def infer_one(self, info: Dict, cfg: Dict) -> Dict[str, np.ndarray]:
        if self.is_bevformerv2:
            return self._infer_one_v2_from_dataset(info, cfg)

        camera_names = camera_names_from_info(info)
        if not camera_names:
            raise KeyError("No camera names found in info.")
        image_paths = build_camera_paths(info, camera_names)
        lidar2img, lidar2cam, cam_intrinsic = resolve_lidar2img(info, camera_names, cfg)
        can_bus = build_can_bus(np.asarray(info["ego_pose"], dtype=np.float32))

        data = dict(
            img_filename=image_paths,
            sample_idx=f"{info['scene_id']}_{int(info['frame_id'])}",
            timestamp=float(info["timestamp"]) / 1e6,
            scene_token=str(info["scene_id"]),
            can_bus=can_bus,
            prev_idx=-1,
            next_idx=-1,
            sweeps=[],
            pts_filename="",
            lidar2img=lidar2img,
            lidar2cam=lidar2cam,
            cam_intrinsic=cam_intrinsic,
            box_type_3d=self.box_type_3d,
            box_mode_3d=self.box_mode_3d,
            img_fields=[],
            bbox3d_fields=[],
            pts_mask_fields=[],
            pts_seg_fields=[],
            bbox_fields=[],
            mask_fields=[],
            seg_fields=[],
        )
        data = self.pipeline(data)
        if "img_metas" in data and hasattr(data["img_metas"], "data"):
            meta = data["img_metas"].data
            if isinstance(meta, dict) and "can_bus" in meta:
                meta["can_bus"] = [float(x) for x in np.asarray(meta["can_bus"]).reshape(-1).tolist()]
        data = self.collate([data], samples_per_gpu=1)
        if self.device.type == "cuda":
            data = self.scatter(data, [self.device.index])[0]
        else:
            data["img_metas"] = data["img_metas"][0].data
            data["img"] = data["img"][0].data

        with self.torch.no_grad():
            result = self.model(return_loss=False, rescale=True, **data)
        score_thresh = float(cfg.get("POST", {}).get("SCORE_THRESH", 0.05))
        max_boxes = int(cfg.get("POST", {}).get("MAX_BOXES", 300))
        convert_to_global = bool(cfg.get("POST", {}).get("CONVERT_TO_GLOBAL", True))
        return parse_bevformer_result(
            result[0],
            ego_pose=np.asarray(info["ego_pose"], dtype=np.float32),
            score_thresh=score_thresh,
            max_boxes=max_boxes,
            convert_to_global=convert_to_global,
        )


def main() -> None:
    args = parse_args()
    if args.mock:
        args.backend = "mock"

    cfg_path = os.path.join(ROOT, args.cfg)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    infos_path = os.path.join(ROOT, "data", "infos", f"{args.split}_infos.pkl")
    infos = load_pkl(infos_path)
    infos = stable_sort_infos(infos)
    if args.start_index > 0:
        infos = infos[args.start_index :]

    out_path = os.path.join(ROOT, "data", "det", f"det_{args.split}.pkl")
    det_out = []
    processed_keys = set()
    if args.resume and os.path.exists(out_path):
        det_out = load_pkl(out_path)
        if isinstance(det_out, list):
            processed_keys = {(str(x["scene_id"]), int(x["frame_id"])) for x in det_out}
        else:
            det_out = []
            processed_keys = set()
    prev_scene = None
    precomputed_index = None
    bevformer_runner: Optional[BevformerRunner] = None
    backend_error = None
    warned_fallback = False
    if args.backend == "bevformer":
        try:
            precomputed_index = load_precomputed_if_any(cfg)
            if precomputed_index is None:
                bevformer_runner = BevformerRunner(cfg, device=args.device, split=args.split)
        except Exception as e:
            backend_error = f"{type(e).__name__}: {e}"

    if args.max_frames > 0:
        infos = infos[: args.max_frames]

    for info in infos:
        key = (str(info["scene_id"]), int(info["frame_id"]))
        if key in processed_keys:
            continue
        scene = info["scene_id"]
        is_new_scene = prev_scene is None or scene != prev_scene or info.get("is_first_frame_of_scene", False)

        if args.backend == "mock":
            pred = mock_detector(info)
        else:
            key = (scene, int(info["frame_id"]))
            if precomputed_index is not None:
                pred = precomputed_index.get(
                    key,
                    {
                        "boxes_3d": np.zeros((0, 9), dtype=np.float32),
                        "scores": np.zeros((0,), dtype=np.float32),
                        "labels": np.zeros((0,), dtype=np.int32),
                    },
                )
            elif bevformer_runner is not None:
                if is_new_scene and cfg.get("SEQUENCE", {}).get("RESET_PREV_BEV_ON_NEW_SCENE", True):
                    bevformer_runner.reset_temporal()
                pred = bevformer_runner.infer_one(info, cfg)
            elif args.allow_mock_fallback:
                if not warned_fallback:
                    print(f"[infer_det] warning: BEVFormer backend unavailable, fallback to mock. reason: {backend_error}")
                    warned_fallback = True
                pred = mock_detector(info)
            else:
                raise RuntimeError(
                    "BEVFormer backend requested but unavailable. "
                    f"reason: {backend_error}. "
                    "Set PRECOMPUTED_DET_PKL in config or use --allow-mock-fallback."
                )

        frame = FrameDet(
            scene_id=scene,
            frame_id=int(info["frame_id"]),
            timestamp=int(info["timestamp"]),
            is_first_frame_of_scene=bool(info.get("is_first_frame_of_scene", False)),
            ego_pose=np.asarray(info["ego_pose"], dtype=np.float32),
            cam_intrinsics={k: np.asarray(v, dtype=np.float32) for k, v in info["cam_intrinsics"].items()},
            cam_extrinsics={k: np.asarray(v, dtype=np.float32) for k, v in info["cam_extrinsics"].items()},
            boxes_3d=pred["boxes_3d"],
            scores=pred["scores"],
            labels=pred["labels"],
            bev_feats_path="",
        )
        det_out.append(frame.to_dict())
        processed_keys.add(key)
        prev_scene = scene
        if args.save_every > 0 and len(det_out) % args.save_every == 0:
            save_pkl(det_out, out_path)

    save_pkl(det_out, out_path)
    print(f"[infer_det] backend={args.backend} saved {len(det_out)} frame detections to {out_path}")


if __name__ == "__main__":
    main()
