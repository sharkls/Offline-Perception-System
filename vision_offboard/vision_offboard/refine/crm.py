from __future__ import annotations

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def predict_crm(scores: np.ndarray, boxes: np.ndarray, score_scale: float, score_bias: float, iou_prior: float) -> dict:
    s = np.asarray(scores, dtype=np.float32)
    b = np.asarray(boxes, dtype=np.float32)
    p = float(np.clip(iou_prior, 1e-3, 1.0))
    score_reg = sigmoid(s * float(score_scale) + float(score_bias)).astype(np.float32)
    motion = np.zeros_like(s, dtype=np.float32)
    if b.shape[0] > 1:
        delta_xy = np.linalg.norm(b[1:, :2] - b[:-1, :2], axis=1)
        motion[1:] = delta_xy.astype(np.float32)
    iou_reg = np.exp(-motion / 8.0).astype(np.float32) * p
    iou_reg = np.clip(iou_reg, 1e-3, 1.0)
    new_scores = np.sqrt(np.clip(score_reg * iou_reg, 1e-6, 1.0)).astype(np.float32)
    return {
        "score_reg": score_reg,
        "iou_reg": iou_reg,
        "new_scores": new_scores,
    }
