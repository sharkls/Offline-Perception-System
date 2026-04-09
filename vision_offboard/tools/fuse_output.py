#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys

import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vision_offboard.common.io import load_pkl, save_pkl
from vision_offboard.fuse.combiner import fuse_track_refine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", default="configs/fuse/fuse.yaml")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--track", default="")
    parser.add_argument("--grm", default="")
    parser.add_argument("--prm", default="")
    parser.add_argument("--crm", default="")
    parser.add_argument("--out", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg_path = os.path.join(ROOT, args.cfg) if not os.path.isabs(args.cfg) else args.cfg
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    use_conf = bool(cfg.get("USE_CONFIDENCE", True))

    track_path = args.track or os.path.join(ROOT, "data", "track", f"track_{args.split}.pkl")
    grm_path = args.grm or os.path.join(ROOT, "data", "refine", "result", f"grm_{args.split}.pkl")
    prm_path = args.prm or os.path.join(ROOT, "data", "refine", "result", f"prm_{args.split}.pkl")
    crm_path = args.crm or os.path.join(ROOT, "data", "refine", "result", f"crm_{args.split}.pkl")
    out_path = args.out or os.path.join(ROOT, "data", "final", f"final_frame_{args.split}.pkl")

    track_data = load_pkl(track_path)
    grm = load_pkl(grm_path) if os.path.exists(grm_path) else {}
    prm = load_pkl(prm_path) if os.path.exists(prm_path) else {}
    crm = load_pkl(crm_path) if os.path.exists(crm_path) else {}

    final_frames = fuse_track_refine(
        track_data=track_data,
        grm_result=grm,
        prm_result=prm,
        crm_result=crm,
        use_confidence=use_conf,
    )
    save_pkl(final_frames, out_path)
    print(f"[fuse_output] saved {len(final_frames)} fused frames to {out_path}")


if __name__ == "__main__":
    main()
