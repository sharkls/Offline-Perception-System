import numpy as np

from vision_offboard.common.box_ops import (
    bev_iou_approx_xywh,
    transform_ego_to_global,
    transform_global_to_ego,
    wrap_yaw,
)


def test_wrap_yaw_range():
    y = np.array([3.5, -4.0], dtype=np.float32)
    out = wrap_yaw(y)
    assert np.all(out < np.pi)
    assert np.all(out >= -np.pi)


def test_bev_iou_identity():
    box = np.array([0, 0, 0, 2, 2, 1, 0, 0, 0], dtype=np.float32)
    iou = bev_iou_approx_xywh(box, box)
    assert iou > 0.99


def test_global_ego_round_trip():
    pose = np.eye(4, dtype=np.float32)
    pose[0, 3] = 3.0
    pose[1, 3] = -2.0
    box = np.array([5, 4, 1, 2, 2, 1, 0.1, 0, 0], dtype=np.float32)
    ego = transform_global_to_ego(box, pose)
    back = transform_ego_to_global(ego, pose)
    assert np.allclose(back[:7], box[:7], atol=1e-4)
