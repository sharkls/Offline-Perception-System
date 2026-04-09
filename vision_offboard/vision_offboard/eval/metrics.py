from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, Tuple

import numpy as np

from vision_offboard.common.box_ops import bev_iou_approx_xywh


def frame_list_to_map(frames: Iterable[Dict]) -> Dict[Tuple[str, int], Dict]:
    out = {}
    for fr in frames:
        out[(str(fr["scene_id"]), int(fr["frame_id"]))] = fr
    return out


def ece_and_brier(conf: np.ndarray, target: np.ndarray, bins: int) -> Tuple[float, float]:
    if conf.size == 0:
        return 0.0, 0.0
    conf = np.clip(conf.astype(np.float32), 0.0, 1.0)
    target = target.astype(np.float32)
    brier = float(np.mean((conf - target) ** 2))
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        if i == bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        if not np.any(mask):
            continue
        acc = float(np.mean(target[mask]))
        avg_conf = float(np.mean(conf[mask]))
        ece += float(np.mean(mask)) * abs(acc - avg_conf)
    return float(ece), brier


def evaluate_with_gt(pred_frames, gt_frames, iou_thresh: float, bins: int) -> Dict:
    gt_map = frame_list_to_map(gt_frames)
    tp, fp, fn = 0, 0, 0
    confs = []
    targets = []
    track_hits = defaultdict(int)
    track_total = defaultdict(int)

    for fr in pred_frames:
        key = (str(fr["scene_id"]), int(fr["frame_id"]))
        gt = gt_map.get(key, None)
        pred_boxes = np.asarray(fr.get("boxes_3d", []), dtype=np.float32)
        pred_scores = np.asarray(fr.get("scores", []), dtype=np.float32)
        pred_labels = np.asarray(fr.get("labels", []), dtype=np.int32)
        obj_ids = np.asarray(fr.get("obj_ids", np.full((pred_boxes.shape[0],), -1)), dtype=np.int64)

        if gt is None:
            fp += int(pred_boxes.shape[0])
            confs.extend(pred_scores.tolist())
            targets.extend([0.0] * int(pred_boxes.shape[0]))
            continue

        gt_boxes = np.asarray(gt.get("boxes_3d", []), dtype=np.float32)
        gt_labels = np.asarray(gt.get("labels", []), dtype=np.int32)
        used_gt = set()
        for i in range(pred_boxes.shape[0]):
            best = -1
            best_iou = -1.0
            for j in range(gt_boxes.shape[0]):
                if j in used_gt:
                    continue
                if int(pred_labels[i]) != int(gt_labels[j]):
                    continue
                iou = bev_iou_approx_xywh(pred_boxes[i], gt_boxes[j])
                if iou > best_iou:
                    best_iou = iou
                    best = j
            ok = best >= 0 and best_iou >= iou_thresh
            if ok:
                used_gt.add(best)
                tp += 1
                targets.append(1.0)
                if int(obj_ids[i]) >= 0:
                    track_hits[int(obj_ids[i])] += 1
            else:
                fp += 1
                targets.append(0.0)
            confs.append(float(pred_scores[i]) if i < pred_scores.shape[0] else 0.0)
            if int(obj_ids[i]) >= 0:
                track_total[int(obj_ids[i])] += 1
        fn += int(max(0, gt_boxes.shape[0] - len(used_gt)))

    precision = float(tp / max(tp + fp, 1))
    recall = float(tp / max(tp + fn, 1))
    map_proxy = precision * recall
    track_recall = [track_hits[k] / max(track_total[k], 1) for k in track_total.keys()]
    amota_proxy = float(np.mean(track_recall)) if track_recall else 0.0
    ece, brier = ece_and_brier(np.asarray(confs, dtype=np.float32), np.asarray(targets, dtype=np.float32), bins=bins)
    return {
        "mAP_proxy": map_proxy,
        "NDS_proxy": map_proxy,
        "AMOTA_proxy": amota_proxy,
        "precision": precision,
        "recall": recall,
        "ECE": ece,
        "Brier": brier,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
    }
