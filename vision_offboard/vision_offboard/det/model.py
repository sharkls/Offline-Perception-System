from __future__ import annotations

from typing import Dict

import numpy as np

from vision_offboard.det.postprocess import postprocess_predictions


class MockDetModel:
    def __init__(self, score_thresh: float = 0.3, max_boxes: int = 300):
        self.score_thresh = float(score_thresh)
        self.max_boxes = int(max_boxes)

    def predict(self, seed: int) -> Dict[str, np.ndarray]:
        rng = np.random.default_rng(int(seed))
        n = int(rng.integers(1, 4))
        pred = {
            "boxes_3d": rng.normal(size=(n, 9)).astype(np.float32),
            "scores": rng.uniform(0.0, 1.0, size=(n,)).astype(np.float32),
            "labels": rng.integers(0, 3, size=(n,), dtype=np.int32),
        }
        return postprocess_predictions(pred, score_thresh=self.score_thresh, max_boxes=self.max_boxes)
