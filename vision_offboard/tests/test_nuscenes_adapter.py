from vision_offboard.common.nuscenes_adapter import temporal_infos_to_gt_frames


def test_temporal_infos_to_gt_frames():
    raw = [
        {
            "scene_token": "scene-a",
            "frame_idx": 3,
            "gt_boxes": [[1, 2, 3, 4, 5, 6, 0.1]],
            "gt_names": ["car"],
            "gt_velocity": [[0.3, 0.4]],
        }
    ]
    frames = temporal_infos_to_gt_frames(raw, ["car", "pedestrian"])
    assert len(frames) == 1
    assert frames[0]["scene_id"] == "scene-a"
    assert frames[0]["frame_id"] == 3
    assert frames[0]["labels"][0] == 0
    assert frames[0]["boxes_3d"].shape == (1, 9)
