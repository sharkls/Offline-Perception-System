import numpy as np

from vision_offboard.fuse.combiner import fuse_track_refine
from vision_offboard.refine.crm import predict_crm
from vision_offboard.refine.grm import apply_grm_delta
from vision_offboard.refine.prm import apply_prm_delta


def test_refine_modules_shapes():
    boxes = np.array([[0, 0, 0, 2, 3, 1, 0, 0, 0]], dtype=np.float32)
    g = apply_grm_delta(boxes, np.array([0.1, 0.2, 0.3, 0.05], dtype=np.float32))
    p = apply_prm_delta(boxes, np.array([1, 2, 3, -0.05, 0.4, 0.5], dtype=np.float32))
    c = predict_crm(np.array([0.8], dtype=np.float32), boxes, score_scale=1.0, score_bias=0.0, iou_prior=0.6)
    assert g.shape == (1, 9)
    assert p.shape == (1, 9)
    assert c["new_scores"].shape == (1,)


def test_fuse_combiner_basic():
    track = {
        "s": {
            1: {
                "frame_id": np.array([0], dtype=np.int64),
                "boxes_3d": np.array([[0, 0, 0, 2, 2, 1, 0, 0, 0]], dtype=np.float32),
                "scores": np.array([0.5], dtype=np.float32),
                "label": 2,
            }
        }
    }
    grm = {"s": {1: {"boxes_3d": np.array([[0, 0, 0, 3, 3, 1, 0.1, 0, 0]], dtype=np.float32)}}}
    prm = {"s": {1: {"boxes_3d": np.array([[1, 1, 0, 2, 2, 1, 0.2, 0.5, 0.6]], dtype=np.float32)}}}
    crm = {"s": {1: {"new_scores": np.array([0.9], dtype=np.float32)}}}
    out = fuse_track_refine(
        track,
        grm,
        prm,
        crm,
        use_geometry=True,
        use_position=True,
        use_confidence=True,
    )
    assert len(out) == 1
    assert out[0]["scores"][0] > 0.8
    assert out[0]["boxes_3d"][0, 0] == 1.0
