#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import subprocess
import sys

import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vision_offboard.common.io import save_pkl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", default="configs/det/bevformer_base.yaml")
    parser.add_argument("--backend", default="mock", choices=["mock", "bevformer"])
    parser.add_argument("--work-dir", default="work_dirs/bevformer_base")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg_path = os.path.join(ROOT, args.cfg) if not os.path.isabs(args.cfg) else args.cfg
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    if args.backend == "mock":
        ckpt = {
            "backend": "mock",
            "note": "MVP mock detector checkpoint placeholder.",
            "cfg": cfg,
        }
        out_path = os.path.join(ROOT, "checkpoints", "det_mock.pth")
        save_pkl(ckpt, out_path)
        print(f"[train_det] mock checkpoint saved to {out_path}")
        return

    third_party_root = str(cfg.get("THIRD_PARTY_ROOT", "./third_party/BEVFormer"))
    if not os.path.isabs(third_party_root):
        third_party_root = os.path.join(ROOT, third_party_root)
    config_rel = str(cfg.get("CONFIG_PATH", "")).strip()
    if not config_rel:
        raise ValueError("CONFIG_PATH is empty in det config")
    config_path = config_rel if os.path.isabs(config_rel) else os.path.join(third_party_root, config_rel)
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config not found: {config_path}")

    cmd = ["python", "tools/train.py", config_path, "--work-dir", os.path.join(ROOT, args.work_dir)]
    print(f"[train_det] command: {' '.join(cmd)}")
    if args.dry_run:
        print("[train_det] dry-run mode, skip execution")
        return
    subprocess.run(cmd, cwd=third_party_root, check=True)


if __name__ == "__main__":
    main()
