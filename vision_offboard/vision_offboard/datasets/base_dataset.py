from __future__ import annotations

from typing import Dict, List


class BaseDataset:
    def __init__(self, samples: List[Dict]):
        self.samples = list(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        return self.samples[idx]
