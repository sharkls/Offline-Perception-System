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
from vision_offboard.common.runtime import resolve_work_root, write_artifact_meta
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
    parser.add_argument("--out-root", default="", help="Optional run root. Defaults to repo root.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    work_root = resolve_work_root(ROOT, args.out_root)
    cfg_path = os.path.join(ROOT, args.cfg) if not os.path.isabs(args.cfg) else args.cfg
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    use_geo = bool(cfg.get("USE_GEOMETRY", True))
    use_pos = bool(cfg.get("USE_POSITION", True))
    use_conf = bool(cfg.get("USE_CONFIDENCE", True))

    if args.track and not os.path.isabs(args.track):
        args.track = os.path.join(work_root, args.track)
    if args.grm and not os.path.isabs(args.grm):
        args.grm = os.path.join(work_root, args.grm)
    if args.prm and not os.path.isabs(args.prm):
        args.prm = os.path.join(work_root, args.prm)
    if args.crm and not os.path.isabs(args.crm):
        args.crm = os.path.join(work_root, args.crm)
    if args.out and not os.path.isabs(args.out):
        args.out = os.path.join(work_root, args.out)
    track_path = args.track or os.path.join(work_root, "data", "track", f"track_{args.split}.pkl")
    grm_path = args.grm or os.path.join(work_root, "data", "refine", "result", f"grm_{args.split}.pkl")
    prm_path = args.prm or os.path.join(work_root, "data", "refine", "result", f"prm_{args.split}.pkl")
    crm_path = args.crm or os.path.join(work_root, "data", "refine", "result", f"crm_{args.split}.pkl")
    out_path = args.out or os.path.join(work_root, "data", "final", f"final_frame_{args.split}.pkl")

    track_data = load_pkl(track_path)
    grm = load_pkl(grm_path) if os.path.exists(grm_path) else {}
    prm = load_pkl(prm_path) if os.path.exists(prm_path) else {}
    crm = load_pkl(crm_path) if os.path.exists(crm_path) else {}

    final_frames = fuse_track_refine(
        track_data=track_data,
        grm_result=grm,
        prm_result=prm,
        crm_result=crm,
        use_geometry=use_geo,
        use_position=use_pos,
        use_confidence=use_conf,
    )
    save_pkl(final_frames, out_path)
    num_boxes = int(sum(len(x.get("boxes_3d", [])) for x in final_frames))
    meta_path = write_artifact_meta(
        artifact_path=out_path,
        tool="fuse_output",
        args_dict=vars(args),
        inputs={"track_path": track_path, "grm_path": grm_path, "prm_path": prm_path, "crm_path": crm_path},
        summary={"num_frames": int(len(final_frames)), "num_boxes": num_boxes},
        config_path=cfg_path,
    )
    print(f"[fuse_output] saved {len(final_frames)} fused frames to {out_path}")
    print(f"[fuse_output] metadata saved to {meta_path}")


if __name__ == "__main__":
    main()
