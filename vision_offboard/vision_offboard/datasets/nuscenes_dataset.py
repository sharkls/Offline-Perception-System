from __future__ import annotations

from typing import Dict, List

from vision_offboard.datasets.base_dataset import BaseDataset


class NuScenesFrameDataset(BaseDataset):
    def __init__(self, samples: List[Dict]):
        ordered = sorted(samples, key=lambda x: (str(x.get("scene_id", "")), int(x.get("frame_id", 0))))
        super().__init__(ordered)

    def scenes(self) -> List[str]:
        out = sorted({str(x.get("scene_id", "")) for x in self.samples})
        return out
