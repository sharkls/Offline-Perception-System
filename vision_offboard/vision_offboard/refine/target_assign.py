from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def build_delta_targets(obj: Dict, stage: str) -> Tuple[np.ndarray, np.ndarray]:
    boxes = np.asarray(obj["boxes_3d"], dtype=np.float32)
    gt = np.asarray(obj["boxes_gt_3d"], dtype=np.float32)
    matched = np.asarray(obj["matched"]).astype(bool)
    if stage == "grm":
        idx = [3, 4, 5, 6]
    elif stage == "prm":
        idx = [0, 1, 2, 6, 7, 8]
    else:
        raise ValueError(f"unsupported stage: {stage}")
    delta = np.zeros((boxes.shape[0], len(idx)), dtype=np.float32)
    if boxes.shape == gt.shape:
        delta = gt[:, idx] - boxes[:, idx]
    return delta, matched
