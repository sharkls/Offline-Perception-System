from __future__ import annotations

import os
import pickle
from typing import Any


def ensure_parent(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)


def save_pkl(obj: Any, path: str) -> None:
    ensure_parent(path)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_pkl(path: str) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)
