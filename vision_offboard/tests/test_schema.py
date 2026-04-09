import numpy as np

from vision_offboard.common.schema import FrameDet


def test_frame_schema_validate():
    f = FrameDet(
        scene_id="s",
        frame_id=0,
        timestamp=0,
        is_first_frame_of_scene=True,
        ego_pose=np.eye(4, dtype=np.float32),
        cam_intrinsics={"cam": np.eye(3, dtype=np.float32)},
        cam_extrinsics={"cam": np.eye(4, dtype=np.float32)},
        boxes_3d=np.zeros((1, 9), dtype=np.float32),
        scores=np.array([0.9], dtype=np.float32),
        labels=np.array([1], dtype=np.int32),
        bev_feats_path="",
    )
    f.validate()
