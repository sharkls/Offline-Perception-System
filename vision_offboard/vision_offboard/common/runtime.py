from __future__ import annotations

import hashlib
import os
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from vision_offboard.common.io import save_json


def resolve_work_root(repo_root: str, out_root: str) -> str:
    if not out_root:
        return repo_root
    if os.path.isabs(out_root):
        return os.path.abspath(out_root)
    cwd_rel = os.path.abspath(out_root)
    if os.path.exists(cwd_rel):
        return cwd_rel
    return os.path.abspath(os.path.join(repo_root, out_root))


def resolve_path(path: str, base_root: str, default_rel: str) -> str:
    if path:
        if os.path.isabs(path):
            return os.path.abspath(path)
        return os.path.abspath(os.path.join(base_root, path))
    return os.path.abspath(os.path.join(base_root, default_rel))


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def artifact_size(path: str) -> int:
    try:
        return int(os.path.getsize(path))
    except OSError:
        return 0


def write_artifact_meta(
    artifact_path: str,
    tool: str,
    args_dict: Dict[str, Any],
    *,
    inputs: Optional[Dict[str, str]] = None,
    summary: Optional[Dict[str, Any]] = None,
    config_path: str = "",
) -> str:
    meta = {
        "tool": tool,
        "created_at_utc": now_utc_iso(),
        "artifact_path": os.path.abspath(artifact_path),
        "artifact_size_bytes": artifact_size(artifact_path),
        "artifact_sha256": sha256_file(artifact_path) if os.path.exists(artifact_path) else "",
        "args": args_dict,
        "inputs": inputs or {},
        "summary": summary or {},
    }
    if config_path:
        cfg_abs = os.path.abspath(config_path)
        meta["config_path"] = cfg_abs
        if os.path.exists(cfg_abs):
            meta["config_sha256"] = sha256_file(cfg_abs)
    meta_path = f"{artifact_path}.meta.json"
    save_json(meta, meta_path)
    return meta_path
