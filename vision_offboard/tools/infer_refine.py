#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, Tuple

import numpy as np
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vision_offboard.common.io import load_pkl, save_pkl
from vision_offboard.common.runtime import resolve_work_root, write_artifact_meta
from vision_offboard.common.box_ops import wrap_yaw
from vision_offboard.refine.crm import predict_crm
from vision_offboard.refine.grm import apply_grm_delta
from vision_offboard.refine.prm import apply_prm_delta

try:
    import torch
    import torch.nn as nn
except Exception:  # pragma: no cover - fallback path
    torch = None
    nn = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", default="configs/refine/grm.yaml")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--object-data", default="")
    parser.add_argument("--ckpt", default="", help="Optional explicit checkpoint path")
    parser.add_argument("--out-root", default="", help="Optional run root. Defaults to repo root.")
    return parser.parse_args()


def parse_stage(cfg_path: str) -> str:
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    stage = str(cfg.get("STAGE", "")).strip().lower()
    if stage not in {"grm", "prm", "crm"}:
        raise ValueError(f"Invalid STAGE in {cfg_path}: {stage}")
    return stage


def _load_feat(path: str, t: int, default_dim: int = 64) -> np.ndarray:
    if not path or not os.path.exists(path):
        return np.zeros((t, default_dim), dtype=np.float32)
    arr = np.load(path)["feat"].astype(np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.shape[0] == t:
        return arr
    out = np.zeros((t, arr.shape[1]), dtype=np.float32)
    n = min(t, arr.shape[0])
    out[:n] = arr[:n]
    return out


def build_object_features(obj: Dict, default_feat_dim: int = 64) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    boxes = np.asarray(obj["boxes_3d"], dtype=np.float32)
    scores = np.asarray(obj["scores"], dtype=np.float32).reshape(-1, 1)
    label = int(obj.get("label", -1))
    t = boxes.shape[0]
    bev = _load_feat(str(obj.get("bev_obj_feats_path", "")), t=t, default_dim=default_feat_dim)
    roi = _load_feat(str(obj.get("roi_multi_view_feats_path", "")), t=t, default_dim=default_feat_dim)
    label_col = np.full((t, 1), float(label), dtype=np.float32)
    x = np.concatenate([boxes, scores, bev, roi, label_col], axis=1).astype(np.float32)
    return x, boxes, scores.reshape(-1), label


def resolve_stage_delta(ckpt: dict, label: int, dim: int) -> np.ndarray:
    default_delta = np.asarray(ckpt.get("mean_delta", np.zeros((dim,), dtype=np.float32)), dtype=np.float32).reshape(-1)
    if default_delta.shape[0] != dim:
        default_delta = np.zeros((dim,), dtype=np.float32)
    per_class = ckpt.get("per_class_mean_delta", {})
    if isinstance(per_class, dict):
        cand = None
        if label in per_class:
            cand = per_class[label]
        elif str(label) in per_class:
            cand = per_class[str(label)]
        if cand is not None:
            cand_arr = np.asarray(cand, dtype=np.float32).reshape(-1)
            if cand_arr.shape[0] == dim:
                return cand_arr
    return default_delta


def build_mlp(input_dim: int, hidden_dim: int, output_dim: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, output_dim),
    )


def load_mlp_model(ckpt: Dict):
    if torch is None or nn is None:
        return None
    if ckpt.get("model_type") != "mlp":
        return None
    state_np = ckpt.get("state_dict", {})
    input_dim = int(ckpt.get("input_dim", 0))
    hidden_dim = int(ckpt.get("hidden_dim", 0))
    output_dim = int(ckpt.get("output_dim", 0))
    if not state_np or input_dim <= 0 or hidden_dim <= 0 or output_dim <= 0:
        return None
    model = build_mlp(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=output_dim)
    state = {k: torch.from_numpy(np.asarray(v)) for k, v in state_np.items()}
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def align_feature_dim(x: np.ndarray, dim: int) -> np.ndarray:
    if x.shape[1] == dim:
        return x
    if x.shape[1] > dim:
        return x[:, :dim]
    out = np.zeros((x.shape[0], dim), dtype=np.float32)
    out[:, : x.shape[1]] = x
    return out


def main() -> None:
    args = parse_args()
    work_root = resolve_work_root(ROOT, args.out_root)
    cfg_path = os.path.join(ROOT, args.cfg) if not os.path.isabs(args.cfg) else args.cfg
    stage = parse_stage(cfg_path)
    if args.object_data and not os.path.isabs(args.object_data):
        args.object_data = os.path.join(work_root, args.object_data)
    if args.ckpt and not os.path.isabs(args.ckpt):
        args.ckpt = os.path.join(work_root, args.ckpt)
    object_data_path = args.object_data or os.path.join(work_root, "data", "refine", f"object_data_{args.split}.pkl")
    ckpt_path = args.ckpt or os.path.join(work_root, "checkpoints", f"{stage}_model.pth")
    out_path = os.path.join(work_root, "data", "refine", "result", f"{stage}_{args.split}.pkl")

    object_data = load_pkl(object_data_path)
    ckpt = load_pkl(ckpt_path)
    default_feat_dim = int(ckpt.get("default_feat_dim", 64))
    mlp = load_mlp_model(ckpt)
    input_dim = int(ckpt.get("input_dim", 0))

    result = {}
    for scene_id, scene_objs in object_data.items():
        result[scene_id] = {}
        for obj_id, obj in scene_objs.items():
            frame_id = np.asarray(obj["frame_id"], dtype=np.int64)
            x, boxes, scores, label = build_object_features(obj, default_feat_dim=default_feat_dim)
            if mlp is not None and input_dim > 0:
                x_in = align_feature_dim(x, input_dim)
                with torch.no_grad():
                    pred = mlp(torch.from_numpy(x_in.astype(np.float32))).detach().cpu().numpy().astype(np.float32)
            else:
                pred = None

            if stage == "grm":
                if pred is not None and pred.shape[1] >= 4:
                    delta = pred[:, :4]
                    boxes_new = boxes.copy()
                    boxes_new[:, 3] = boxes[:, 3] + delta[:, 0]
                    boxes_new[:, 4] = boxes[:, 4] + delta[:, 1]
                    boxes_new[:, 5] = boxes[:, 5] + delta[:, 2]
                    boxes_new[:, 6] = wrap_yaw(boxes[:, 6] + delta[:, 3])
                    result[scene_id][int(obj_id)] = {
                        "frame_id": frame_id,
                        "boxes_3d": boxes_new.astype(np.float32),
                        "delta_geometry": delta.astype(np.float32),
                    }
                else:
                    delta_vec = resolve_stage_delta(ckpt, label=label, dim=4)
                    boxes_new = apply_grm_delta(boxes, delta_vec)
                    result[scene_id][int(obj_id)] = {
                        "frame_id": frame_id,
                        "boxes_3d": boxes_new,
                        "delta_geometry": np.tile(delta_vec.reshape(1, -1), (boxes.shape[0], 1)),
                    }
            elif stage == "prm":
                if pred is not None and pred.shape[1] >= 6:
                    delta = pred[:, :6]
                    boxes_new = boxes.copy()
                    boxes_new[:, 0] = boxes[:, 0] + delta[:, 0]
                    boxes_new[:, 1] = boxes[:, 1] + delta[:, 1]
                    boxes_new[:, 2] = boxes[:, 2] + delta[:, 2]
                    boxes_new[:, 6] = wrap_yaw(boxes[:, 6] + delta[:, 3])
                    boxes_new[:, 7] = boxes[:, 7] + delta[:, 4]
                    boxes_new[:, 8] = boxes[:, 8] + delta[:, 5]
                    result[scene_id][int(obj_id)] = {
                        "frame_id": frame_id,
                        "boxes_3d": boxes_new.astype(np.float32),
                        "delta_position": delta.astype(np.float32),
                    }
                else:
                    delta_vec = resolve_stage_delta(ckpt, label=label, dim=6)
                    boxes_new = apply_prm_delta(boxes, delta_vec)
                    result[scene_id][int(obj_id)] = {
                        "frame_id": frame_id,
                        "boxes_3d": boxes_new,
                        "delta_position": np.tile(delta_vec.reshape(1, -1), (boxes.shape[0], 1)),
                    }
            else:
                if pred is not None and pred.shape[1] >= 2:
                    score_reg = 1.0 / (1.0 + np.exp(-pred[:, 0]))
                    iou_reg = 1.0 / (1.0 + np.exp(-pred[:, 1]))
                    score_reg = np.clip(score_reg, 1e-3, 1.0).astype(np.float32)
                    iou_reg = np.clip(iou_reg, 1e-3, 1.0).astype(np.float32)
                    new_scores = np.sqrt(np.clip(score_reg * iou_reg, 1e-6, 1.0)).astype(np.float32)
                    result[scene_id][int(obj_id)] = {
                        "frame_id": frame_id,
                        "score_reg": score_reg,
                        "iou_reg": iou_reg,
                        "new_scores": new_scores,
                    }
                else:
                    crm_pred = predict_crm(
                        scores=scores,
                        boxes=boxes,
                        score_scale=float(ckpt.get("score_scale", 1.0)),
                        score_bias=float(ckpt.get("score_bias", 0.0)),
                        iou_prior=float(ckpt.get("iou_prior", 0.1)),
                    )
                    result[scene_id][int(obj_id)] = {"frame_id": frame_id, **crm_pred}

    save_pkl(result, out_path)
    num_objs = int(sum(len(v) for v in result.values()))
    meta_path = write_artifact_meta(
        artifact_path=out_path,
        tool="infer_refine",
        args_dict=vars(args),
        inputs={"object_data_path": object_data_path, "ckpt_path": ckpt_path},
        summary={"stage": stage, "num_scenes": int(len(result)), "num_objects": num_objs},
        config_path=cfg_path,
    )
    print(f"[infer_refine] stage={stage} saved result to {out_path}")
    print(f"[infer_refine] metadata saved to {meta_path}")


if __name__ == "__main__":
    main()
