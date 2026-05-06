from __future__ import annotations

from typing import List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from vision_offboard.common.box_ops import bev_iou_approx_xywh


def build_iou_cost_matrix(track_boxes: np.ndarray, det_boxes: np.ndarray, high_cost: float = 1e4) -> np.ndarray:
    t = np.asarray(track_boxes, dtype=np.float32)
    d = np.asarray(det_boxes, dtype=np.float32)
    cost = np.full((t.shape[0], d.shape[0]), float(high_cost), dtype=np.float32)
    for i in range(t.shape[0]):
        for j in range(d.shape[0]):
            iou = bev_iou_approx_xywh(t[i], d[j])
            cost[i, j] = 1.0 - float(iou)
    return cost


def hungarian_match(cost: np.ndarray, gate: float = 0.9) -> List[Tuple[int, int]]:
    if cost.size == 0:
        return []
    row_idx, col_idx = linear_sum_assignment(cost)
    out = []
    for r, c in zip(row_idx.tolist(), col_idx.tolist()):
        if float(cost[r, c]) <= float(gate):
            out.append((int(r), int(c)))
    return out
