from __future__ import annotations

import numpy as np

from vision_offboard.common.box_ops import wrap_yaw


def apply_prm_delta(boxes: np.ndarray, delta: np.ndarray) -> np.ndarray:
    out = np.asarray(boxes, dtype=np.float32).copy()
    d = np.asarray(delta, dtype=np.float32).reshape(-1)
    if d.shape[0] != 6:
        raise ValueError(f"prm delta must be length 6, got {d.shape}")
    out[:, 0] += float(d[0])
    out[:, 1] += float(d[1])
    out[:, 2] += float(d[2])
    out[:, 6] = wrap_yaw(out[:, 6] + float(d[3]))
    out[:, 7] += float(d[4])
    out[:, 8] += float(d[5])
    return out
