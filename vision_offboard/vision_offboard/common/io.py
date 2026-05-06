from __future__ import annotations

import json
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


def save_json(obj: Any, path: str, *, indent: int = 2) -> None:
    ensure_parent(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
