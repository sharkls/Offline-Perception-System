from __future__ import annotations

import numpy as np


class ScoreThresholdHead:
    def __init__(self, score_thresh: float = 0.3, max_boxes: int = 300):
        self.score_thresh = float(score_thresh)
        self.max_boxes = int(max_boxes)

    def filter(self, boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray):
        boxes = np.asarray(boxes, dtype=np.float32)
        scores = np.asarray(scores, dtype=np.float32)
        labels = np.asarray(labels, dtype=np.int32)
        keep = np.where(scores >= self.score_thresh)[0]
        if keep.size > 0:
            keep = keep[np.argsort(-scores[keep])]
        if self.max_boxes > 0:
            keep = keep[: self.max_boxes]
        return boxes[keep], scores[keep], labels[keep]
