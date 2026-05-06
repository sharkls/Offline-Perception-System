import numpy as np

from vision_offboard.common.geometry import build_se3, invert_se3
from vision_offboard.common.registry import Registry
from vision_offboard.datasets.object_track_dataset import ObjectTrackDataset
from vision_offboard.det.model import MockDetModel
from vision_offboard.refine.losses import mse_loss
from vision_offboard.track.tracker import OfflineTracker


def test_registry_build():
    reg = Registry("x")

    @reg.register("a")
    def _factory(v=1):
        return {"v": v}

    out = reg.build("a", v=3)
    assert out["v"] == 3


def test_geometry_invert():
    T = build_se3(np.eye(3, dtype=np.float32), np.array([1, 2, 3], dtype=np.float32))
    inv = invert_se3(T)
    eye = inv @ T
    assert np.allclose(eye, np.eye(4, dtype=np.float32), atol=1e-5)


def test_mock_det_and_tracker():
    pred = MockDetModel(score_thresh=0.0, max_boxes=10).predict(seed=123)
    tracker = OfflineTracker(iou_gate=1.0, max_age=2)
    out = tracker.step(pred["boxes_3d"], pred["labels"])
    assert len(out) == pred["boxes_3d"].shape[0]


def test_object_track_dataset_and_loss():
    object_data = {"s": {1: {"frame_id": np.array([0, 1], dtype=np.int64)}}}
    ds = ObjectTrackDataset(object_data)
    assert len(ds) == 1
    assert mse_loss(np.array([1, 2], dtype=np.float32), np.array([1, 1], dtype=np.float32)) > 0.0
