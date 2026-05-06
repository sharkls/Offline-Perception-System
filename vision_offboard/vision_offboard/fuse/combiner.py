from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

import numpy as np


def fuse_track_refine(
    track_data: Dict,
    grm_result: Dict,
    prm_result: Dict,
    crm_result: Dict,
    use_geometry: bool,
    use_position: bool,
    use_confidence: bool,
) -> List[Dict]:
    def _safe_overwrite_columns(dst: np.ndarray, src: np.ndarray, cols: List[int]) -> None:
        src_arr = np.asarray(src, dtype=np.float32)
        if src_arr.ndim != 2 or dst.ndim != 2:
            return
        n = min(dst.shape[0], src_arr.shape[0])
        if n <= 0:
            return
        dst[:n, cols] = src_arr[:n, cols]

    def _safe_overwrite_scores(dst_scores: np.ndarray, new_scores: np.ndarray) -> np.ndarray:
        out = np.asarray(dst_scores, dtype=np.float32).copy()
        src = np.asarray(new_scores, dtype=np.float32).reshape(-1)
        n = min(out.shape[0], src.shape[0])
        if n > 0:
            out[:n] = src[:n]
        return out

    by_frame = defaultdict(lambda: {"boxes": [], "scores": [], "labels": [], "obj_ids": []})
    for scene_id, scene_objs in track_data.items():
        for obj_id, obj in scene_objs.items():
            frame_id = np.asarray(obj["frame_id"], dtype=np.int64)
            boxes = np.asarray(obj["boxes_3d"], dtype=np.float32).copy()
            scores = np.asarray(obj["scores"], dtype=np.float32).copy()
            label = int(obj["label"])

            g = grm_result.get(scene_id, {}).get(int(obj_id))
            p = prm_result.get(scene_id, {}).get(int(obj_id))
            c = crm_result.get(scene_id, {}).get(int(obj_id))
            if use_geometry and g is not None and "boxes_3d" in g:
                _safe_overwrite_columns(boxes, g["boxes_3d"], [3, 4, 5, 6])
            if use_position and p is not None and "boxes_3d" in p:
                _safe_overwrite_columns(boxes, p["boxes_3d"], [0, 1, 2, 6, 7, 8])
            if use_confidence and c is not None and "new_scores" in c:
                scores = _safe_overwrite_scores(scores, c["new_scores"])

            for i, fid in enumerate(frame_id.tolist()):
                slot = by_frame[(scene_id, int(fid))]
                slot["boxes"].append(boxes[i])
                slot["scores"].append(float(scores[i]))
                slot["labels"].append(label)
                slot["obj_ids"].append(int(obj_id))

    final_frames = []
    for (scene_id, fid), pack in by_frame.items():
        final_frames.append(
            {
                "scene_id": scene_id,
                "frame_id": int(fid),
                "boxes_3d": np.asarray(pack["boxes"], dtype=np.float32),
                "scores": np.asarray(pack["scores"], dtype=np.float32),
                "labels": np.asarray(pack["labels"], dtype=np.int32),
                "obj_ids": np.asarray(pack["obj_ids"], dtype=np.int64),
            }
        )
    return sorted(final_frames, key=lambda x: (x["scene_id"], x["frame_id"]))
