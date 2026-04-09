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

from vision_offboard.common.box_ops import bev_iou_approx_xywh, wrap_yaw
from vision_offboard.common.io import load_pkl, save_pkl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", default="configs/refine/grm.yaml")
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--object-data", default="")
    parser.add_argument("--iou-label", default="")
    parser.add_argument("--out", default="", help="Optional checkpoint output path")
    return parser.parse_args()


def parse_stage(cfg_path: str) -> str:
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    stage = str(cfg.get("STAGE", "")).strip().lower()
    if stage not in {"grm", "prm", "crm"}:
        raise ValueError(f"Invalid STAGE in {cfg_path}: {stage}")
    return stage


def iter_objects(object_data: Dict):
    for scene_id, scene_objs in object_data.items():
        for obj_id, obj in scene_objs.items():
            yield scene_id, int(obj_id), obj


def fit_grm_or_prm(object_data: Dict, stage: str) -> Tuple[np.ndarray, int]:
    assert stage in {"grm", "prm"}
    indices = [3, 4, 5, 6] if stage == "grm" else [0, 1, 2, 6, 7, 8]
    deltas = []
    for _, _, obj in iter_objects(object_data):
        boxes = np.asarray(obj["boxes_3d"], dtype=np.float32)
        gt = np.asarray(obj["boxes_gt_3d"], dtype=np.float32)
        matched = np.asarray(obj["matched"]).astype(bool)
        if boxes.shape != gt.shape:
            continue
        valid = np.where(matched)[0]
        if valid.size == 0:
            continue
        for idx in valid.tolist():
            d = gt[idx, indices] - boxes[idx, indices]
            if stage in {"grm", "prm"}:
                yaw_delta = wrap_yaw(np.array([d[3] if stage == "grm" else d[3]], dtype=np.float32))[0]
                d[3] = yaw_delta
            deltas.append(d.astype(np.float32))
    if not deltas:
        return np.zeros((len(indices),), dtype=np.float32), 0
    arr = np.stack(deltas, axis=0)
    return np.mean(arr, axis=0).astype(np.float32), int(arr.shape[0])


def compute_iou_label_from_object_data(object_data: Dict) -> Dict:
    iou_label = {}
    for scene_id, scene_objs in object_data.items():
        iou_label[scene_id] = {}
        for obj_id, obj in scene_objs.items():
            boxes = np.asarray(obj["boxes_3d"], dtype=np.float32)
            gt = np.asarray(obj["boxes_gt_3d"], dtype=np.float32)
            matched = np.asarray(obj["matched"]).astype(bool)
            out = np.zeros((boxes.shape[0],), dtype=np.float32)
            for i in range(boxes.shape[0]):
                if matched[i]:
                    out[i] = float(bev_iou_approx_xywh(boxes[i], gt[i]))
            iou_label[scene_id][int(obj_id)] = out
    return iou_label


def fit_crm(object_data: Dict, iou_label: Dict) -> Dict:
    scores = []
    labels = []
    for scene_id, obj_id, obj in iter_objects(object_data):
        s = np.asarray(obj["scores"], dtype=np.float32)
        y = np.asarray(iou_label.get(scene_id, {}).get(obj_id, np.zeros_like(s)), dtype=np.float32)
        if y.shape != s.shape:
            y = np.zeros_like(s)
        scores.append(s)
        labels.append(y)

    if not scores:
        return {"score_bias": 0.0, "score_scale": 1.0, "iou_prior": 0.1, "samples": 0}

    x = np.concatenate(scores, axis=0).astype(np.float32)
    y = np.concatenate(labels, axis=0).astype(np.float32)
    prior = float(np.clip(np.mean(y), 1e-3, 1.0))
    centered = y - x
    bias = float(np.mean(centered))
    # Keep scale stable in MVP; defer full calibration learning to next stage.
    scale = 1.0
    return {
        "score_bias": bias,
        "score_scale": scale,
        "iou_prior": prior,
        "samples": int(x.shape[0]),
    }


def main() -> None:
    args = parse_args()
    cfg_path = os.path.join(ROOT, args.cfg) if not os.path.isabs(args.cfg) else args.cfg
    stage = parse_stage(cfg_path)

    object_data_path = args.object_data or os.path.join(ROOT, "data", "refine", f"object_data_{args.split}.pkl")
    object_data = load_pkl(object_data_path)

    ckpt = {
        "stage": stage,
        "object_data_path": object_data_path,
    }
    if stage in {"grm", "prm"}:
        mean_delta, n = fit_grm_or_prm(object_data, stage)
        ckpt["mean_delta"] = mean_delta
        ckpt["train_samples"] = n
    else:
        iou_label_path = args.iou_label or os.path.join(ROOT, "data", "refine", f"iou_label_{args.split}.pkl")
        if os.path.exists(iou_label_path):
            iou_label = load_pkl(iou_label_path)
        else:
            iou_label = compute_iou_label_from_object_data(object_data)
            print(
                f"[train_refine] warning: iou label file not found, using fallback labels from object_data: {iou_label_path}"
            )
        ckpt.update(fit_crm(object_data, iou_label))

    out_path = args.out or os.path.join(ROOT, "checkpoints", f"{stage}_model.pth")
    save_pkl(ckpt, out_path)
    print(f"[train_refine] stage={stage} saved checkpoint to {out_path}")
    if "train_samples" in ckpt:
        print(f"[train_refine] train_samples={ckpt['train_samples']} mean_delta={ckpt['mean_delta']}")
    if stage == "crm":
        print(
            f"[train_refine] crm_samples={ckpt['samples']} iou_prior={ckpt['iou_prior']:.4f} bias={ckpt['score_bias']:.4f}"
        )


if __name__ == "__main__":
    main()
