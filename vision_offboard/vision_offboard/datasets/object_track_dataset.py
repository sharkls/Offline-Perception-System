from __future__ import annotations

from typing import Dict, List, Tuple


class ObjectTrackDataset:
    def __init__(self, object_data: Dict):
        self.object_data = object_data
        self.keys: List[Tuple[str, int]] = []
        for scene_id, scene_objs in object_data.items():
            for obj_id in scene_objs.keys():
                self.keys.append((str(scene_id), int(obj_id)))
        self.keys.sort(key=lambda x: (x[0], x[1]))

    def __len__(self) -> int:
        return len(self.keys)

    def __getitem__(self, idx: int):
        scene_id, obj_id = self.keys[idx]
        return scene_id, obj_id, self.object_data[scene_id][obj_id]
