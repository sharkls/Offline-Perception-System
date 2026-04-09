from __future__ import annotations

import numpy as np

from vision_offboard.common.box_ops import wrap_yaw


def apply_grm_delta(boxes: np.ndarray, delta: np.ndarray) -> np.ndarray:
    out = np.asarray(boxes, dtype=np.float32).copy()
    d = np.asarray(delta, dtype=np.float32).reshape(-1)
    if d.shape[0] != 4:
        raise ValueError(f"grm delta must be length 4, got {d.shape}")
    out[:, 3] += float(d[0])
    out[:, 4] += float(d[1])
    out[:, 5] += float(d[2])
    out[:, 6] = wrap_yaw(out[:, 6] + float(d[3]))
    return out
