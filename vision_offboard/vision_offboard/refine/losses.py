from __future__ import annotations

import numpy as np


def mse_loss(pred: np.ndarray, target: np.ndarray) -> float:
    p = np.asarray(pred, dtype=np.float32)
    t = np.asarray(target, dtype=np.float32)
    if p.shape != t.shape or p.size == 0:
        return 0.0
    return float(np.mean((p - t) ** 2))


def smooth_l1_loss(pred: np.ndarray, target: np.ndarray, beta: float = 1.0) -> float:
    p = np.asarray(pred, dtype=np.float32)
    t = np.asarray(target, dtype=np.float32)
    if p.shape != t.shape or p.size == 0:
        return 0.0
    d = np.abs(p - t)
    b = float(max(beta, 1e-6))
    loss = np.where(d < b, 0.5 * (d ** 2) / b, d - 0.5 * b)
    return float(np.mean(loss))
