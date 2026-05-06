#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="fast_smoke", choices=["fast_smoke", "real_val_sanity"])
    parser.add_argument("--out-root", default="", help="Run root. Defaults to data/mock_runs/<mode>_<ts> for fast smoke.")
    parser.add_argument("--det-cfg", default="configs/det/bevformer_base.yaml")
    parser.add_argument("--track-cfg", default="configs/track/offline_tracker.yaml")
    parser.add_argument("--fuse-cfg", default="configs/fuse/fuse.yaml")
    parser.add_argument("--backend", default="mock", choices=["mock", "bevformer"])
    parser.add_argument("--gt", default="", help="Optional GT pkl for eval.")
    parser.add_argument("--input-infos", default="", help="Optional infos pkl path for real_val_sanity preprocess.")
    return parser.parse_args()


def run_cmd(cmd):
    print("[regression] run:", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def default_out_root(mode: str) -> str:
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    if mode == "fast_smoke":
        return os.path.join(ROOT, "data", "mock_runs", f"reg_{mode}_{ts}")
    return ROOT


def main() -> None:
    args = parse_args()
    py = sys.executable
    out_root = args.out_root.strip() or default_out_root(args.mode)
    cmds = []
    if args.mode == "fast_smoke":
        cmds = [
            [py, "tools/preprocess.py", "--split", "train", "--mock", "--out-root", out_root],
            [py, "tools/infer_det.py", "--split", "train", "--backend", "mock", "--out-root", out_root],
            [py, "tools/run_track.py", "--split", "train", "--cfg", args.track_cfg, "--out-root", out_root],
            [py, "tools/prepare_object_data.py", "--split", "train", "--out-root", out_root],
            [py, "tools/train_refine.py", "--cfg", "configs/refine/grm.yaml", "--split", "train", "--out-root", out_root],
            [py, "tools/train_refine.py", "--cfg", "configs/refine/prm.yaml", "--split", "train", "--out-root", out_root],
            [py, "tools/infer_refine.py", "--cfg", "configs/refine/grm.yaml", "--split", "train", "--out-root", out_root],
            [py, "tools/infer_refine.py", "--cfg", "configs/refine/prm.yaml", "--split", "train", "--out-root", out_root],
            [py, "tools/gen_iou_label.py", "--split", "train", "--out-root", out_root],
            [py, "tools/train_refine.py", "--cfg", "configs/refine/crm.yaml", "--split", "train", "--out-root", out_root],
            [py, "tools/preprocess.py", "--split", "val", "--mock", "--out-root", out_root],
            [py, "tools/infer_det.py", "--split", "val", "--backend", "mock", "--out-root", out_root],
            [py, "tools/run_track.py", "--split", "val", "--cfg", args.track_cfg, "--out-root", out_root],
            [py, "tools/prepare_object_data.py", "--split", "val", "--out-root", out_root],
            [py, "tools/infer_refine.py", "--cfg", "configs/refine/grm.yaml", "--split", "val", "--out-root", out_root],
            [py, "tools/infer_refine.py", "--cfg", "configs/refine/prm.yaml", "--split", "val", "--out-root", out_root],
            [py, "tools/infer_refine.py", "--cfg", "configs/refine/crm.yaml", "--split", "val", "--out-root", out_root],
            [py, "tools/fuse_output.py", "--cfg", args.fuse_cfg, "--split", "val", "--out-root", out_root],
            [py, "tools/eval.py", "--pred", "data/final/final_frame_val.pkl", "--out-root", out_root],
        ]
    else:
        in_infos = args.input_infos.strip()
        if in_infos and not os.path.isabs(in_infos):
            in_infos = os.path.join(out_root, in_infos)
        if not in_infos:
            in_infos = os.path.join(out_root, "data", "raw", "val_infos.pkl")
        if not os.path.exists(in_infos):
            raise SystemExit(
                "[regression] real_val_sanity missing infos pkl. "
                f"Expected: {in_infos}. "
                "Pass --input-infos <path> or prepare data/raw/val_infos.pkl first."
            )
        cmds = [
            [py, "tools/preprocess.py", "--split", "val", "--input-infos", in_infos],
            [py, "tools/infer_det.py", "--split", "val", "--backend", args.backend, "--cfg", args.det_cfg],
            [py, "tools/run_track.py", "--split", "val", "--cfg", args.track_cfg],
            [py, "tools/fuse_output.py", "--split", "val", "--cfg", args.fuse_cfg],
            [py, "tools/eval.py", "--pred", "data/final/final_frame_val.pkl"] + (["--gt", args.gt] if args.gt else []),
        ]
    for cmd in cmds:
        run_cmd(cmd)
    print(f"[regression] done. mode={args.mode}, out_root={out_root}")


if __name__ == "__main__":
    main()
