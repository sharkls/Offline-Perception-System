from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

import numpy as np


def fuse_track_refine(
    track_data: Dict,
    grm_result: Dict,
    prm_result: Dict,
    crm_result: Dict,
    use_confidence: bool,
) -> List[Dict]:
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
            if g is not None and "boxes_3d" in g:
                boxes[:, [3, 4, 5, 6]] = np.asarray(g["boxes_3d"], dtype=np.float32)[:, [3, 4, 5, 6]]
            if p is not None and "boxes_3d" in p:
                boxes[:, [0, 1, 2, 6, 7, 8]] = np.asarray(p["boxes_3d"], dtype=np.float32)[:, [0, 1, 2, 6, 7, 8]]
            if use_confidence and c is not None and "new_scores" in c:
                scores = np.asarray(c["new_scores"], dtype=np.float32)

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
