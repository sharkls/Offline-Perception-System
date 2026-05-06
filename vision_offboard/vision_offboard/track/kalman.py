from __future__ import annotations

import numpy as np


class SimpleCVKalman:
    def __init__(self, box9: np.ndarray):
        b = np.asarray(box9, dtype=np.float32).reshape(-1)
        self.state = b.copy()

    def predict(self, dt: float = 1.0) -> np.ndarray:
        out = self.state.copy()
        out[0] += out[7] * float(dt)
        out[1] += out[8] * float(dt)
        self.state = out
        return out

    def update(self, obs_box9: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs_box9, dtype=np.float32).reshape(-1)
        self.state = 0.7 * self.state + 0.3 * obs
        return self.state.copy()
