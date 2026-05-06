from __future__ import annotations

from typing import Any, Callable, Dict


class Registry:
    def __init__(self, name: str):
        self.name = str(name)
        self._items: Dict[str, Callable[..., Any]] = {}

    def register(self, key: str):
        name = str(key)

        def _wrap(obj: Callable[..., Any]):
            if name in self._items:
                raise KeyError(f"{self.name}: duplicate key `{name}`")
            self._items[name] = obj
            return obj

        return _wrap

    def get(self, key: str) -> Callable[..., Any]:
        if key not in self._items:
            raise KeyError(f"{self.name}: key `{key}` not found")
        return self._items[key]

    def build(self, key: str, **kwargs):
        return self.get(key)(**kwargs)

    def keys(self):
        return list(self._items.keys())
