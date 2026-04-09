#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vision_offboard.eval.metrics import evaluate_with_gt
from vision_offboard.common.io import load_pkl
from vision_offboard.common.nuscenes_adapter import load_gt_frames
from vision_offboard.common.schema import EvalSummary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", default="data/final/final_frame_val.pkl")
    parser.add_argument("--gt", default="", help="Optional GT frame list pkl for proxy metrics/calibration")
    parser.add_argument("--det-cfg", default="configs/det/bevformer_base.yaml")
    parser.add_argument("--iou-thresh", type=float, default=0.5)
    parser.add_argument("--bins", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pred_path = os.path.join(ROOT, args.pred) if not os.path.isabs(args.pred) else args.pred
    frames = load_pkl(pred_path)

    num_frames = len(frames)
    num_boxes = int(sum(len(fr["boxes_3d"]) for fr in frames))
    track_ids = set()
    for fr in frames:
        if "obj_ids" in fr:
            track_ids.update(list(map(int, fr["obj_ids"])))

    summary = EvalSummary(num_frames=num_frames, num_boxes=num_boxes, num_tracks=len(track_ids)).to_dict()
    if args.gt:
        gt_path = os.path.join(ROOT, args.gt) if not os.path.isabs(args.gt) else args.gt
        gt_frames = load_gt_frames(gt_path, root=ROOT, det_cfg_path=args.det_cfg)
        summary.update(evaluate_with_gt(frames, gt_frames, iou_thresh=args.iou_thresh, bins=args.bins))

    out_path = os.path.join(ROOT, "data", "final", "eval_summary.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("[eval] summary:", summary)
    print(f"[eval] saved to {out_path}")


if __name__ == "__main__":
    main()
