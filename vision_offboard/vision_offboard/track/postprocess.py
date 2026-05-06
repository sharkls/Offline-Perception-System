from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

import numpy as np


def track_records_to_frames(records: List[Dict], scene_id: str, frame_id: int) -> List[Dict]:
    by_frame = defaultdict(lambda: {"boxes": [], "labels": [], "obj_ids": []})
    for r in records:
        slot = by_frame[(scene_id, int(frame_id))]
        slot["boxes"].append(np.asarray(r["box"], dtype=np.float32))
        slot["labels"].append(int(r["label"]))
        slot["obj_ids"].append(int(r["track_id"]))
    out = []
    for (scene, fid), pack in by_frame.items():
        out.append(
            {
                "scene_id": scene,
                "frame_id": int(fid),
                "boxes_3d": np.asarray(pack["boxes"], dtype=np.float32),
                "labels": np.asarray(pack["labels"], dtype=np.int32),
                "obj_ids": np.asarray(pack["obj_ids"], dtype=np.int64),
            }
        )
    return out
