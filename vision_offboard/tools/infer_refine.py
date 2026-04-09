#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vision_offboard.common.io import load_pkl, save_pkl
from vision_offboard.refine.crm import predict_crm
from vision_offboard.refine.grm import apply_grm_delta
from vision_offboard.refine.prm import apply_prm_delta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", default="configs/refine/grm.yaml")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--object-data", default="")
    parser.add_argument("--ckpt", default="", help="Optional explicit checkpoint path")
    return parser.parse_args()


def parse_stage(cfg_path: str) -> str:
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    stage = str(cfg.get("STAGE", "")).strip().lower()
    if stage not in {"grm", "prm", "crm"}:
        raise ValueError(f"Invalid STAGE in {cfg_path}: {stage}")
    return stage


def main() -> None:
    args = parse_args()
    cfg_path = os.path.join(ROOT, args.cfg) if not os.path.isabs(args.cfg) else args.cfg
    stage = parse_stage(cfg_path)
    object_data_path = args.object_data or os.path.join(ROOT, "data", "refine", f"object_data_{args.split}.pkl")
    ckpt_path = args.ckpt or os.path.join(ROOT, "checkpoints", f"{stage}_model.pth")

    object_data = load_pkl(object_data_path)
    ckpt = load_pkl(ckpt_path)

    result = {}
    for scene_id, scene_objs in object_data.items():
        result[scene_id] = {}
        for obj_id, obj in scene_objs.items():
            frame_id = np.asarray(obj["frame_id"], dtype=np.int64)
            boxes = np.asarray(obj["boxes_3d"], dtype=np.float32)
            scores = np.asarray(obj["scores"], dtype=np.float32)

            if stage == "grm":
                delta = np.asarray(ckpt.get("mean_delta", np.zeros((4,), dtype=np.float32)), dtype=np.float32)
                boxes_new = apply_grm_delta(boxes, delta)
                result[scene_id][int(obj_id)] = {
                    "frame_id": frame_id,
                    "boxes_3d": boxes_new,
                    "delta_geometry": np.tile(delta.reshape(1, -1), (boxes.shape[0], 1)),
                }
            elif stage == "prm":
                delta = np.asarray(ckpt.get("mean_delta", np.zeros((6,), dtype=np.float32)), dtype=np.float32)
                boxes_new = apply_prm_delta(boxes, delta)
                result[scene_id][int(obj_id)] = {
                    "frame_id": frame_id,
                    "boxes_3d": boxes_new,
                    "delta_position": np.tile(delta.reshape(1, -1), (boxes.shape[0], 1)),
                }
            else:
                crm_pred = predict_crm(
                    scores=scores,
                    boxes=boxes,
                    score_scale=float(ckpt.get("score_scale", 1.0)),
                    score_bias=float(ckpt.get("score_bias", 0.0)),
                    iou_prior=float(ckpt.get("iou_prior", 0.1)),
                )
                result[scene_id][int(obj_id)] = {
                    "frame_id": frame_id,
                    **crm_pred,
                }

    out_path = os.path.join(ROOT, "data", "refine", "result", f"{stage}_{args.split}.pkl")
    save_pkl(result, out_path)
    print(f"[infer_refine] stage={stage} saved result to {out_path}")


if __name__ == "__main__":
    main()
