from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from vision_offboard.track.association import build_iou_cost_matrix, hungarian_match
from vision_offboard.track.kalman import SimpleCVKalman


@dataclass
class TrackState:
    tid: int
    label: int
    kf: SimpleCVKalman
    last_box: np.ndarray
    misses: int = 0


class OfflineTracker:
    def __init__(self, iou_gate: float = 0.9, max_age: int = 10):
        self.iou_gate = float(iou_gate)
        self.max_age = int(max_age)
        self._next_tid = 0
        self._active: List[TrackState] = []

    def _new_tid(self) -> int:
        tid = self._next_tid
        self._next_tid += 1
        return tid

    def step(self, boxes: np.ndarray, labels: np.ndarray) -> List[Dict]:
        boxes = np.asarray(boxes, dtype=np.float32)
        labels = np.asarray(labels, dtype=np.int32)
        outputs = []
        if self._active and boxes.shape[0] > 0:
            track_boxes = np.stack([t.last_box for t in self._active], axis=0)
            cost = build_iou_cost_matrix(track_boxes, boxes)
            pairs = hungarian_match(cost, gate=self.iou_gate)
            matched_tracks = set()
            matched_dets = set()
            for ti, di in pairs:
                trk = self._active[ti]
                if int(labels[di]) != int(trk.label):
                    continue
                trk.last_box = trk.kf.update(boxes[di])
                trk.misses = 0
                matched_tracks.add(ti)
                matched_dets.add(di)
                outputs.append({"track_id": trk.tid, "box": trk.last_box.copy(), "label": trk.label})
            kept = []
            for i, trk in enumerate(self._active):
                if i not in matched_tracks:
                    trk.misses += 1
                    trk.last_box = trk.kf.predict()
                if trk.misses <= self.max_age:
                    kept.append(trk)
            self._active = kept
            for i in range(boxes.shape[0]):
                if i in matched_dets:
                    continue
                tid = self._new_tid()
                trk = TrackState(tid=tid, label=int(labels[i]), kf=SimpleCVKalman(boxes[i]), last_box=boxes[i].copy())
                self._active.append(trk)
                outputs.append({"track_id": tid, "box": boxes[i].copy(), "label": int(labels[i])})
        else:
            for i in range(boxes.shape[0]):
                tid = self._new_tid()
                trk = TrackState(tid=tid, label=int(labels[i]), kf=SimpleCVKalman(boxes[i]), last_box=boxes[i].copy())
                self._active.append(trk)
                outputs.append({"track_id": tid, "box": boxes[i].copy(), "label": int(labels[i])})
        return outputs
