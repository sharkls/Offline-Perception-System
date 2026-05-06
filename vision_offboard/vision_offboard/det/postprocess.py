from __future__ import annotations

import numpy as np

from vision_offboard.det.head import ScoreThresholdHead


def postprocess_predictions(pred: dict, score_thresh: float, max_boxes: int) -> dict:
    head = ScoreThresholdHead(score_thresh=score_thresh, max_boxes=max_boxes)
    boxes, scores, labels = head.filter(
        np.asarray(pred.get("boxes_3d", []), dtype=np.float32),
        np.asarray(pred.get("scores", []), dtype=np.float32),
        np.asarray(pred.get("labels", []), dtype=np.int32),
    )
    return {"boxes_3d": boxes, "scores": scores, "labels": labels}
