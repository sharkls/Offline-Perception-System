#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from typing import Dict, Iterable, List, Tuple

import numpy as np
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vision_offboard.common.box_ops import bev_iou_approx_xywh
from vision_offboard.common.io import load_pkl, save_pkl
from vision_offboard.common.nuscenes_adapter import load_gt_frames
from vision_offboard.common.runtime import resolve_work_root, write_artifact_meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--track", default="", help="Optional explicit track pkl path")
    parser.add_argument("--gt", default="", help="Optional GT frame pkl path/list[frame_dict]")
    parser.add_argument("--det-cfg", default="configs/det/bevformer_base.yaml")
    parser.add_argument("--feat-dim", type=int, default=64)
    parser.add_argument("--iou-match-thresh", type=float, default=0.5)
    parser.add_argument("--center-dist-thresh", type=float, default=10.0)
    parser.add_argument("--out-root", default="", help="Optional run root. Defaults to repo root.")
    return parser.parse_args()


def resolve_default_gt_path(split: str, det_cfg_path: str, work_root: str) -> str:
    if split not in {"train", "val"}:
        return ""
    cfg_path = det_cfg_path if os.path.isabs(det_cfg_path) else os.path.join(ROOT, det_cfg_path)
    candidates = []
    if os.path.exists(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            det_cfg = yaml.safe_load(f) or {}
        ds_root = str(det_cfg.get("NUSCENES_ROOT", "")).strip()
        if ds_root:
            candidates.append(ds_root if os.path.isabs(ds_root) else os.path.join(ROOT, ds_root))
    candidates.extend(
        [
            "/share/Data/nuscenes",
            os.path.join(work_root, "data", "raw", "nuscenes"),
        ]
    )
    for ds_root in candidates:
        p = os.path.join(ds_root, f"nuscenes_infos_temporal_{split}.pkl")
        if os.path.exists(p):
            return p
    return ""


def deterministic_feat(scene_id: str, obj_id: int, frame_id: int, box: np.ndarray, score: float, dim: int) -> np.ndarray:
    seed = abs(hash((scene_id, int(obj_id), int(frame_id)))) % (2**32)
    rng = np.random.default_rng(seed)
    base = np.array(
        [
            box[0],
            box[1],
            box[2],
            box[3],
            box[4],
            box[5],
            np.sin(box[6]),
            np.cos(box[6]),
            box[7],
            box[8],
            float(score),
        ],
        dtype=np.float32,
    )
    if dim <= base.shape[0]:
        return base[:dim]
    feat = np.zeros((dim,), dtype=np.float32)
    feat[: base.shape[0]] = base
    feat[base.shape[0] :] = rng.normal(loc=0.0, scale=0.03, size=dim - base.shape[0]).astype(np.float32)
    return feat


def track_to_scene_frame_map(track_data: Dict) -> Dict[str, Dict[int, List[Dict]]]:
    frame_map: Dict[str, Dict[int, List[Dict]]] = defaultdict(lambda: defaultdict(list))
    for scene_id, scene_tracks in track_data.items():
        for obj_id, obj in scene_tracks.items():
            fids = np.asarray(obj["frame_id"]).astype(np.int64)
            boxes = np.asarray(obj["boxes_3d"], dtype=np.float32)
            label = int(obj["label"])
            for i, fid in enumerate(fids.tolist()):
                frame_map[scene_id][int(fid)].append(
                    {
                        "obj_id": int(obj_id),
                        "label": label,
                        "box": boxes[i],
                    }
                )
    return frame_map


def frames_to_scene_frame_map(frames: Iterable[Dict]) -> Dict[str, Dict[int, List[Dict]]]:
    scene_map: Dict[str, Dict[int, List[Dict]]] = defaultdict(lambda: defaultdict(list))
    for fr in frames:
        scene = fr["scene_id"]
        fid = int(fr["frame_id"])
        boxes = np.asarray(fr.get("boxes_3d", []), dtype=np.float32)
        labels = np.asarray(fr.get("labels", []), dtype=np.int32)
        for i in range(boxes.shape[0]):
            scene_map[scene][fid].append({"label": int(labels[i]), "box": boxes[i]})
    return scene_map


def match_gt_box(
    gt_candidates: List[Dict], pred_box: np.ndarray, pred_label: int, iou_thresh: float, center_dist_thresh: float
) -> Tuple[np.ndarray, bool]:
    best_iou = -1.0
    best_box = None
    best_dist = float("inf")
    best_box_by_dist = None
    for gt in gt_candidates:
        if int(gt["label"]) != int(pred_label):
            continue
        gt_box = np.asarray(gt["box"], dtype=np.float32)
        iou = bev_iou_approx_xywh(pred_box, gt_box)
        if iou > best_iou:
            best_iou = iou
            best_box = gt_box
        dist = float(np.linalg.norm(np.asarray(pred_box[:2], dtype=np.float32) - gt_box[:2]))
        if dist < best_dist:
            best_dist = dist
            best_box_by_dist = gt_box
    if best_box is None or best_iou < iou_thresh:
        if best_box_by_dist is not None and best_dist <= center_dist_thresh:
            return np.asarray(best_box_by_dist, dtype=np.float32), True
        return np.zeros((9,), dtype=np.float32), False
    return np.asarray(best_box, dtype=np.float32), True


def main() -> None:
    args = parse_args()
    work_root = resolve_work_root(ROOT, args.out_root)
    if args.track and not os.path.isabs(args.track):
        args.track = os.path.join(work_root, args.track)
    track_path = args.track or os.path.join(work_root, "data", "track", f"track_{args.split}.pkl")
    object_data_path = os.path.join(work_root, "data", "refine", f"object_data_{args.split}.pkl")
    feat_root = os.path.join(work_root, "data", "refine", "features", args.split)

    track_data = load_pkl(track_path)
    gt_frame_map: Dict[str, Dict[int, List[Dict]]] = {}
    gt_path = args.gt
    if not gt_path:
        gt_path = resolve_default_gt_path(args.split, args.det_cfg, work_root=work_root)
    if gt_path:
        if not os.path.isabs(gt_path):
            gt_path = os.path.join(ROOT, gt_path)
        gt_raw = load_pkl(gt_path)
        if isinstance(gt_raw, dict) and "infos" in gt_raw:
            gt_frames = load_gt_frames(gt_raw, root=ROOT, det_cfg_path=args.det_cfg)
            gt_frame_map = frames_to_scene_frame_map(gt_frames)
        elif isinstance(gt_raw, list):
            if gt_raw and isinstance(gt_raw[0], dict) and "gt_boxes" in gt_raw[0]:
                gt_frames = load_gt_frames(gt_raw, root=ROOT, det_cfg_path=args.det_cfg)
                gt_frame_map = frames_to_scene_frame_map(gt_frames)
            else:
                gt_frame_map = frames_to_scene_frame_map(gt_raw)
        elif isinstance(gt_raw, dict):
            # Accept track-like GT dict format.
            gt_frame_map = track_to_scene_frame_map(gt_raw)
        else:
            raise TypeError(f"Unsupported GT format at {gt_path}: {type(gt_raw)}")
        print(f"[prepare_object_data] using GT source: {gt_path}")
    else:
        print("[prepare_object_data] warning: no GT source found, matched flags will be all False.")

    os.makedirs(feat_root, exist_ok=True)
    object_data = {}
    total_obj = 0
    total_frames = 0
    matched_frames = 0

    for scene_id, scene_tracks in track_data.items():
        object_data[scene_id] = {}
        for obj_id, trk in scene_tracks.items():
            frame_id = np.asarray(trk["frame_id"], dtype=np.int64)
            boxes = np.asarray(trk["boxes_3d"], dtype=np.float32)
            scores = np.asarray(trk["scores"], dtype=np.float32)
            label = int(trk["label"])
            t = boxes.shape[0]

            bev_feats = np.stack(
                [deterministic_feat(scene_id, int(obj_id), int(frame_id[i]), boxes[i], float(scores[i]), args.feat_dim) for i in range(t)]
            ).astype(np.float16)
            roi_feats = np.stack(
                [deterministic_feat(scene_id + "_roi", int(obj_id), int(frame_id[i]), boxes[i], float(scores[i]), args.feat_dim) for i in range(t)]
            ).astype(np.float16)

            safe_scene = str(scene_id).replace("/", "_")
            bev_path = os.path.join(feat_root, f"{safe_scene}_{obj_id}_bev.npz")
            roi_path = os.path.join(feat_root, f"{safe_scene}_{obj_id}_roi.npz")
            np.savez_compressed(bev_path, feat=bev_feats)
            np.savez_compressed(roi_path, feat=roi_feats)

            gt_boxes = np.zeros((t, 9), dtype=np.float32)
            matched = np.zeros((t,), dtype=np.bool_)
            if gt_frame_map:
                for i in range(t):
                    fid = int(frame_id[i])
                    gt_candidates = gt_frame_map.get(scene_id, {}).get(fid, [])
                    gt_box, ok = match_gt_box(
                        gt_candidates,
                        boxes[i],
                        label,
                        args.iou_match_thresh,
                        args.center_dist_thresh,
                    )
                    gt_boxes[i] = gt_box
                    matched[i] = bool(ok)

            object_data[scene_id][int(obj_id)] = {
                "label": label,
                "matched_tracklet": bool(np.any(matched)),
                "matched": matched,
                "frame_id": frame_id,
                "boxes_3d": boxes,
                "boxes_gt_3d": gt_boxes,
                "scores": scores,
                "bev_obj_feats_path": bev_path,
                "roi_multi_view_feats_path": roi_path,
            }
            total_obj += 1
            total_frames += int(t)
            matched_frames += int(np.sum(matched))

    save_pkl(object_data, object_data_path)
    meta_path = write_artifact_meta(
        artifact_path=object_data_path,
        tool="prepare_object_data",
        args_dict=vars(args),
        inputs={"track_path": track_path, "gt_path": gt_path or ""},
        summary={
            "objects": int(total_obj),
            "frames": int(total_frames),
            "matched_frames": int(matched_frames),
            "feat_dim": int(args.feat_dim),
        },
    )
    print(f"[prepare_object_data] saved object data to {object_data_path}")
    print(
        f"[prepare_object_data] objects={total_obj}, frames={total_frames}, matched_frames={matched_frames}, feat_dim={args.feat_dim}"
    )
    print(f"[prepare_object_data] metadata saved to {meta_path}")


if __name__ == "__main__":
    main()
