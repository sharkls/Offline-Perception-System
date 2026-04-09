#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vision_offboard.common.box_ops import bev_iou_approx_xywh
from vision_offboard.common.io import load_pkl, save_pkl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--object-data", default="")
    parser.add_argument("--grm", default="")
    parser.add_argument("--prm", default="")
    parser.add_argument("--out", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    object_data_path = args.object_data or os.path.join(ROOT, "data", "refine", f"object_data_{args.split}.pkl")
    grm_path = args.grm or os.path.join(ROOT, "data", "refine", "result", f"grm_{args.split}.pkl")
    prm_path = args.prm or os.path.join(ROOT, "data", "refine", "result", f"prm_{args.split}.pkl")
    out_path = args.out or os.path.join(ROOT, "data", "refine", f"iou_label_{args.split}.pkl")

    object_data = load_pkl(object_data_path)
    grm_result = load_pkl(grm_path) if os.path.exists(grm_path) else {}
    prm_result = load_pkl(prm_path) if os.path.exists(prm_path) else {}

    iou_label = {}
    total = 0
    matched = 0
    for scene_id, scene_objs in object_data.items():
        iou_label[scene_id] = {}
        for obj_id, obj in scene_objs.items():
            boxes = np.asarray(obj["boxes_3d"], dtype=np.float32).copy()
            gt = np.asarray(obj["boxes_gt_3d"], dtype=np.float32)
            mask = np.asarray(obj["matched"]).astype(bool)

            g = grm_result.get(scene_id, {}).get(int(obj_id))
            p = prm_result.get(scene_id, {}).get(int(obj_id))
            if g is not None and "boxes_3d" in g:
                boxes[:, [3, 4, 5, 6]] = np.asarray(g["boxes_3d"], dtype=np.float32)[:, [3, 4, 5, 6]]
            if p is not None and "boxes_3d" in p:
                boxes[:, [0, 1, 2, 6, 7, 8]] = np.asarray(p["boxes_3d"], dtype=np.float32)[:, [0, 1, 2, 6, 7, 8]]

            out = np.zeros((boxes.shape[0],), dtype=np.float32)
            for i in range(boxes.shape[0]):
                total += 1
                if mask[i]:
                    out[i] = float(bev_iou_approx_xywh(boxes[i], gt[i]))
                    matched += 1
            iou_label[scene_id][int(obj_id)] = out

    save_pkl(iou_label, out_path)
    print(f"[gen_iou_label] saved IoU labels to {out_path}")
    print(f"[gen_iou_label] frames={total}, matched_frames={matched}")


if __name__ == "__main__":
    main()
