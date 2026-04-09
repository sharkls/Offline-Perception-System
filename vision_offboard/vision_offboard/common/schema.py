from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List

import numpy as np

BOX_DIM = 9


@dataclass
class FrameDet:
    scene_id: str
    frame_id: int
    timestamp: int
    is_first_frame_of_scene: bool
    ego_pose: np.ndarray
    cam_intrinsics: Dict[str, np.ndarray]
    cam_extrinsics: Dict[str, np.ndarray]
    boxes_3d: np.ndarray
    scores: np.ndarray
    labels: np.ndarray
    bev_feats_path: str

    def validate(self) -> None:
        if self.boxes_3d.ndim != 2 or self.boxes_3d.shape[1] != BOX_DIM:
            raise ValueError(f"boxes_3d must be [N,{BOX_DIM}], got {self.boxes_3d.shape}")
        if self.scores.shape[0] != self.boxes_3d.shape[0]:
            raise ValueError("scores length mismatch")
        if self.labels.shape[0] != self.boxes_3d.shape[0]:
            raise ValueError("labels length mismatch")

    def to_dict(self) -> Dict[str, Any]:
        self.validate()
        return asdict(self)


@dataclass
class TrackObj:
    obj_id: int
    label: int
    state: str
    frame_id: np.ndarray
    boxes_3d: np.ndarray
    scores: np.ndarray
    hits: np.ndarray
    vel: np.ndarray

    def validate(self) -> None:
        if self.boxes_3d.ndim != 2 or self.boxes_3d.shape[1] != BOX_DIM:
            raise ValueError(f"track boxes must be [T,{BOX_DIM}], got {self.boxes_3d.shape}")


@dataclass
class EvalSummary:
    num_frames: int
    num_boxes: int
    num_tracks: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
