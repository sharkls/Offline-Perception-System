import numpy as np

from tools.run_track import filter_detections


def test_filter_detections_fallback_keeps_topk_when_threshold_too_high():
    boxes = np.arange(27, dtype=np.float32).reshape(3, 9)
    scores = np.array([0.12, 0.30, 0.25], dtype=np.float32)
    labels = np.array([1, 1, 2], dtype=np.int32)
    cfg = {"INPUT": {"SCORE_THRESH": 0.35, "MAX_BOXES": 2}}

    out_boxes, out_scores, out_labels = filter_detections(boxes, scores, labels, cfg)

    assert out_boxes.shape == (2, 9)
    assert np.allclose(out_scores, np.array([0.30, 0.25], dtype=np.float32))
    assert np.array_equal(out_labels, np.array([1, 2], dtype=np.int32))
