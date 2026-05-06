#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vision_offboard.common.box_ops import bev_iou_approx_xywh
from vision_offboard.common.io import load_pkl, save_pkl
from vision_offboard.common.runtime import resolve_work_root, write_artifact_meta


@dataclass
class ActiveTrack:
    tid: int
    label: int
    last_box: np.ndarray
    last_frame: int
    age: int
    misses: int
    reid_feat: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", default="configs/track/offline_tracker.yaml")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--out-root", default="", help="Optional run root. Defaults to repo root.")
    return parser.parse_args()


def filter_detections(boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray, cfg: Dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    score_thresh = float(cfg.get("INPUT", {}).get("SCORE_THRESH", 0.0))
    max_boxes = int(cfg.get("INPUT", {}).get("MAX_BOXES", 0))
    order_all = np.argsort(-scores) if scores.size > 0 else np.empty((0,), dtype=np.int64)
    keep = np.where(scores >= score_thresh)[0]
    if keep.size > 0:
        keep = keep[np.argsort(-scores[keep])]
    elif order_all.size > 0:
        # Fallback: avoid empty-frame collapse when thresholds are stricter than model score range.
        keep = order_all
    if max_boxes > 0:
        keep = keep[:max_boxes]
    return boxes[keep], scores[keep], labels[keep]


def motion_dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a[:2] - b[:2]))


def simple_reid_feat(box: np.ndarray) -> np.ndarray:
    feat = np.array([box[3], box[4], box[5], np.sin(box[6]), np.cos(box[6]), box[7], box[8]], dtype=np.float32)
    norm = np.linalg.norm(feat) + 1e-6
    return feat / norm


def score_pair(trk_box: np.ndarray, det_box: np.ndarray, w_iou: float, w_motion: float, w_reid: float, trk_feat: np.ndarray) -> float:
    iou = bev_iou_approx_xywh(trk_box, det_box)
    m = motion_dist(trk_box, det_box)
    m_score = np.exp(-m / 10.0)
    det_feat = simple_reid_feat(det_box)
    reid_sim = float(np.clip(np.dot(trk_feat, det_feat), -1.0, 1.0))
    return float(w_iou * iou + w_motion * m_score + w_reid * reid_sim)


def to_frame_map(det_frames: List[Dict]) -> Dict[str, List[Dict]]:
    scene_map = defaultdict(list)
    for fr in det_frames:
        scene_map[fr["scene_id"]].append(fr)
    for k in scene_map:
        scene_map[k] = sorted(scene_map[k], key=lambda x: int(x["frame_id"]))
    return scene_map


def run_scene_tracking(frames: List[Dict], cfg: Dict, start_tid: int) -> Tuple[Dict[int, Dict], int, List[Dict]]:
    w_iou = float(cfg["ASSOCIATION"].get("W_IOU", 0.7))
    w_motion = float(cfg["ASSOCIATION"].get("W_MOTION", 0.3))
    w_reid = float(cfg["ASSOCIATION"].get("W_REID", 0.0))
    iou_gate = float(cfg["ASSOCIATION"].get("IOU_GATE", 0.1))
    motion_gate = float(cfg["ASSOCIATION"].get("MOTION_GATE", 20.0))
    max_age = int(cfg.get("TRACK_AGE", {}).get("MAX_AGE", 30))

    active: List[ActiveTrack] = []
    tracks: Dict[int, Dict] = {}
    drops: List[Dict] = []
    next_tid = start_tid

    for fr in frames:
        boxes = np.asarray(fr["boxes_3d"], dtype=np.float32)
        scores = np.asarray(fr["scores"], dtype=np.float32)
        labels = np.asarray(fr["labels"], dtype=np.int32)
        boxes, scores, labels = filter_detections(boxes, scores, labels, cfg)
        used_det = set()
        if active and boxes.shape[0] > 0:
            high_cost = 1e4
            cost = np.full((len(active), boxes.shape[0]), high_cost, dtype=np.float32)
            sim = np.zeros((len(active), boxes.shape[0]), dtype=np.float32)
            for t_idx, trk in enumerate(active):
                for d_idx in range(boxes.shape[0]):
                    if int(labels[d_idx]) != int(trk.label):
                        continue
                    iou = bev_iou_approx_xywh(trk.last_box, boxes[d_idx])
                    mot = motion_dist(trk.last_box, boxes[d_idx])
                    if iou < iou_gate or mot > motion_gate:
                        continue
                    s = score_pair(trk.last_box, boxes[d_idx], w_iou, w_motion, w_reid, trk.reid_feat)
                    sim[t_idx, d_idx] = s
                    cost[t_idx, d_idx] = 1.0 - s

            row_idx, col_idx = linear_sum_assignment(cost)
            matched_track_indices = set()
            for r, c in zip(row_idx.tolist(), col_idx.tolist()):
                if cost[r, c] >= high_cost:
                    continue
                trk = active[r]
                used_det.add(c)
                matched_track_indices.add(r)
                trk.last_box = boxes[c]
                trk.last_frame = int(fr["frame_id"])
                trk.age += 1
                trk.misses = 0
                trk.reid_feat = simple_reid_feat(boxes[c])
                tracks[trk.tid]["frame_id"].append(int(fr["frame_id"]))
                tracks[trk.tid]["boxes_3d"].append(boxes[c])
                tracks[trk.tid]["scores"].append(float(scores[c]))
                tracks[trk.tid]["hits"].append(1)
                tracks[trk.tid]["vel"].append(boxes[c][7:9])

            # Age unmatched tracks and keep alive until max_age.
            new_active = []
            for idx, trk in enumerate(active):
                if idx not in matched_track_indices:
                    trk.misses += 1
                if trk.misses <= max_age:
                    new_active.append(trk)
            active = new_active
        elif active:
            # No detections this frame: only age existing tracks.
            new_active = []
            for trk in active:
                trk.misses += 1
                if trk.misses <= max_age:
                    new_active.append(trk)
            active = new_active

        for i in range(boxes.shape[0]):
            if i in used_det:
                continue
            tid = next_tid
            next_tid += 1
            used_det.add(i)
            active.append(
                ActiveTrack(
                    tid=tid,
                    label=int(labels[i]),
                    last_box=boxes[i],
                    last_frame=int(fr["frame_id"]),
                    age=1,
                    misses=0,
                    reid_feat=simple_reid_feat(boxes[i]),
                )
            )
            tracks[tid] = {
                "obj_id": tid,
                "label": int(labels[i]),
                "state": "dynamic",
                "frame_id": [int(fr["frame_id"])],
                "boxes_3d": [boxes[i]],
                "scores": [float(scores[i])],
                "hits": [1],
                "vel": [boxes[i][7:9]],
            }

        drop_idx = [i for i in range(boxes.shape[0]) if i not in used_det]
        if drop_idx:
            drops.append({
                "scene_id": fr["scene_id"],
                "frame_id": int(fr["frame_id"]),
                "boxes_3d": boxes[drop_idx],
                "scores": scores[drop_idx],
                "labels": labels[drop_idx],
            })

    for tid, tk in tracks.items():
        for key in ["frame_id", "boxes_3d", "scores", "hits", "vel"]:
            tk[key] = np.asarray(tk[key])
    return tracks, next_tid, drops


def main() -> None:
    args = parse_args()
    work_root = resolve_work_root(ROOT, args.out_root)
    cfg_path = os.path.join(ROOT, args.cfg) if not os.path.isabs(args.cfg) else args.cfg
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    det_path = os.path.join(work_root, "data", "det", f"det_{args.split}.pkl")
    det_frames = load_pkl(det_path)
    scene_map = to_frame_map(det_frames)

    track_all = {}
    drop_all = {}
    final_frames = []
    next_tid = 0
    for scene_id, frames in scene_map.items():
        tracks, next_tid, drops = run_scene_tracking(frames, cfg, next_tid)
        track_all[scene_id] = tracks
        drop_all[scene_id] = drops

        by_frame = defaultdict(lambda: {"boxes": [], "scores": [], "labels": [], "obj_ids": []})
        for tid, tk in tracks.items():
            for idx, fid in enumerate(tk["frame_id"]):
                by_frame[int(fid)]["boxes"].append(tk["boxes_3d"][idx])
                by_frame[int(fid)]["scores"].append(tk["scores"][idx])
                by_frame[int(fid)]["labels"].append(tk["label"])
                by_frame[int(fid)]["obj_ids"].append(tid)

        for fid, pack in by_frame.items():
            final_frames.append({
                "scene_id": scene_id,
                "frame_id": int(fid),
                "boxes_3d": np.asarray(pack["boxes"], dtype=np.float32),
                "scores": np.asarray(pack["scores"], dtype=np.float32),
                "labels": np.asarray(pack["labels"], dtype=np.int32),
                "obj_ids": np.asarray(pack["obj_ids"], dtype=np.int64),
            })

    final_frames = sorted(final_frames, key=lambda x: (x["scene_id"], x["frame_id"]))

    track_path = os.path.join(work_root, "data", "track", f"track_{args.split}.pkl")
    drop_path = os.path.join(work_root, "data", "track", f"drop_{args.split}.pkl")
    final_path = os.path.join(work_root, "data", "final", f"final_frame_{args.split}.pkl")

    save_pkl(track_all, track_path)
    save_pkl(drop_all, drop_path)
    save_pkl(final_frames, final_path)
    total_tracks = int(sum(len(v) for v in track_all.values()))
    total_boxes = int(sum(len(fr["boxes_3d"]) for fr in final_frames))
    track_meta = write_artifact_meta(
        artifact_path=track_path,
        tool="run_track",
        args_dict=vars(args),
        inputs={"det_path": det_path},
        summary={"num_scenes": int(len(track_all)), "num_tracks": total_tracks},
        config_path=cfg_path,
    )
    final_meta = write_artifact_meta(
        artifact_path=final_path,
        tool="run_track",
        args_dict=vars(args),
        inputs={"det_path": det_path},
        summary={"num_frames": int(len(final_frames)), "num_boxes": total_boxes},
        config_path=cfg_path,
    )

    print(f"[run_track] tracks saved to {track_path}")
    print(f"[run_track] final frames saved to {final_path}")
    print(f"[run_track] metadata saved to {track_meta} and {final_meta}")


if __name__ == "__main__":
    main()
