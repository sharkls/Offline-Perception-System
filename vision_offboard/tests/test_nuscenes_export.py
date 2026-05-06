import os

from vision_offboard.common.io import load_json, save_pkl
from vision_offboard.common.nuscenes_adapter import load_det_class_names
from vision_offboard.eval.nuscenes_export import export_detection_json, export_tracking_json, load_scene_frame_to_token


def test_export_detection_and_tracking(tmp_path):
    infos = [{"scene_id": "s", "frame_id": 1, "source_token": "tok-1"}]
    infos_path = tmp_path / "infos.pkl"
    save_pkl(infos, str(infos_path))
    token_map = load_scene_frame_to_token(str(infos_path))
    frames = [
        {
            "scene_id": "s",
            "frame_id": 1,
            "boxes_3d": [[0, 0, 0, 2, 2, 1, 0, 0, 0]],
            "scores": [0.9],
            "labels": [0],
            "obj_ids": [7],
        }
    ]
    det_out = tmp_path / "det.json"
    trk_out = tmp_path / "trk.json"
    export_detection_json(frames, class_names=["car"], token_map=token_map, out_path=str(det_out))
    export_tracking_json(frames, class_names=["car"], token_map=token_map, out_path=str(trk_out))
    det = load_json(str(det_out))
    trk = load_json(str(trk_out))
    assert os.path.exists(det_out)
    assert os.path.exists(trk_out)
    assert "tok-1" in det["results"]
    assert "tok-1" in trk["results"]


def test_load_det_class_names_with_mmengine_fallback():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    classes = load_det_class_names(root=repo_root, det_cfg_path="configs/det/bevformer_base.yaml")
    assert isinstance(classes, list)
    assert len(classes) > 0
