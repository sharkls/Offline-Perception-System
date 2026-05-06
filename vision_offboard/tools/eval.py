#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vision_offboard.common.io import load_pkl, save_json
from vision_offboard.common.nuscenes_adapter import load_det_class_names, load_gt_frames
from vision_offboard.common.runtime import resolve_work_root, write_artifact_meta
from vision_offboard.common.schema import EvalSummary
from vision_offboard.eval.metrics import evaluate_with_gt
from vision_offboard.eval.nuscenes_export import (
    export_detection_json,
    export_tracking_json,
    infer_split_from_path,
    load_scene_frame_to_token,
    split_to_eval_set,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", default="data/final/final_frame_val.pkl")
    parser.add_argument("--gt", default="", help="Optional GT frame list pkl for proxy metrics/calibration")
    parser.add_argument("--det-cfg", default="configs/det/bevformer_base.yaml")
    parser.add_argument("--out", default="", help="Optional explicit summary json output path")
    parser.add_argument("--iou-thresh", type=float, default=0.5)
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--out-root", default="", help="Optional run root. Defaults to repo root.")
    parser.add_argument("--official", action="store_true", help="Export nuScenes official format and optionally run evaluator.")
    parser.add_argument("--official-mode", default="auto", choices=["auto", "detection", "tracking"])
    parser.add_argument("--official-export-dir", default="", help="Directory for official exports. Defaults to data/final/official.")
    parser.add_argument("--infos", default="", help="Frame infos pkl for sample token mapping.")
    parser.add_argument("--nusc-root", default="", help="nuScenes dataroot for official evaluator.")
    parser.add_argument("--nusc-version", default="v1.0-mini")
    parser.add_argument("--official-no-eval", action="store_true", help="Only export official json, skip evaluator call.")
    return parser.parse_args()


def maybe_run_official_detection(result_path: str, nusc_root: str, nusc_version: str, eval_set: str, output_dir: str):
    from nuscenes import NuScenes
    from nuscenes.eval.detection.config import config_factory
    from nuscenes.eval.detection.evaluate import DetectionEval

    nusc = NuScenes(version=nusc_version, dataroot=nusc_root, verbose=False)
    cfg = config_factory("detection_cvpr_2019")
    evaluator = DetectionEval(
        nusc=nusc,
        config=cfg,
        result_path=result_path,
        eval_set=eval_set,
        output_dir=output_dir,
        verbose=False,
    )
    return evaluator.main(plot_examples=0, render_curves=False)


def maybe_run_official_tracking(result_path: str, nusc_root: str, nusc_version: str, eval_set: str, output_dir: str):
    from nuscenes.eval.tracking.config import config_factory
    from nuscenes.eval.tracking.evaluate import TrackingEval

    cfg = config_factory("tracking_nips_2019")
    evaluator = TrackingEval(
        config=cfg,
        result_path=result_path,
        eval_set=eval_set,
        output_dir=output_dir,
        nusc_version=nusc_version,
        nusc_dataroot=nusc_root,
        verbose=False,
    )
    return evaluator.main()


def main() -> None:
    args = parse_args()
    work_root = resolve_work_root(ROOT, args.out_root)
    pred_path = os.path.join(work_root, args.pred) if not os.path.isabs(args.pred) else args.pred
    frames = load_pkl(pred_path)

    num_frames = len(frames)
    num_boxes = int(sum(len(fr["boxes_3d"]) for fr in frames))
    track_ids = set()
    for fr in frames:
        if "obj_ids" in fr:
            track_ids.update(list(map(int, fr["obj_ids"])))

    summary = EvalSummary(num_frames=num_frames, num_boxes=num_boxes, num_tracks=len(track_ids)).to_dict()
    gt_path = ""
    if args.gt:
        gt_path = os.path.join(work_root, args.gt) if not os.path.isabs(args.gt) else args.gt
        gt_frames = load_gt_frames(gt_path, root=ROOT, det_cfg_path=args.det_cfg)
        summary.update(evaluate_with_gt(frames, gt_frames, iou_thresh=args.iou_thresh, bins=args.bins))

    if args.official:
        mode = args.official_mode
        if mode == "auto":
            mode = "tracking" if any("obj_ids" in fr for fr in frames) else "detection"
        infos_path = args.infos
        if not infos_path:
            split_guess = infer_split_from_path(pred_path)
            infos_path = os.path.join(work_root, "data", "infos", f"{split_guess}_infos.pkl")
        if not os.path.isabs(infos_path):
            infos_path = os.path.join(work_root, infos_path)
        token_map = load_scene_frame_to_token(infos_path) if os.path.exists(infos_path) else {}
        class_names = load_det_class_names(root=ROOT, det_cfg_path=args.det_cfg)
        export_dir = args.official_export_dir or os.path.join(work_root, "data", "final", "official")
        if not os.path.isabs(export_dir):
            export_dir = os.path.join(work_root, export_dir)
        os.makedirs(export_dir, exist_ok=True)
        split_guess = infer_split_from_path(pred_path)
        export_path = os.path.join(export_dir, f"{mode}_results_{split_guess}.json")
        if mode == "tracking":
            export_tracking_json(frames, class_names=class_names, token_map=token_map, out_path=export_path)
        else:
            export_detection_json(frames, class_names=class_names, token_map=token_map, out_path=export_path)
        summary["official_export_path"] = export_path
        summary["official_mode"] = mode

        if not args.official_no_eval:
            nusc_root = args.nusc_root.strip()
            if not nusc_root:
                summary["official_eval_error"] = "nusc-root is empty. Skip evaluator."
            elif not os.path.isdir(nusc_root):
                summary["official_eval_error"] = f"nusc-root not found: {nusc_root}"
            else:
                eval_set = split_to_eval_set(split_guess, args.nusc_version)
                try:
                    if mode == "tracking":
                        metrics = maybe_run_official_tracking(
                            result_path=export_path,
                            nusc_root=nusc_root,
                            nusc_version=args.nusc_version,
                            eval_set=eval_set,
                            output_dir=export_dir,
                        )
                    else:
                        metrics = maybe_run_official_detection(
                            result_path=export_path,
                            nusc_root=nusc_root,
                            nusc_version=args.nusc_version,
                            eval_set=eval_set,
                            output_dir=export_dir,
                        )
                    summary["official_metrics"] = metrics
                    summary["official_eval_set"] = eval_set
                except Exception as e:  # pragma: no cover
                    summary["official_eval_error"] = f"{type(e).__name__}: {e}"

    out_path = args.out or os.path.join(work_root, "data", "final", "eval_summary.json")
    if not os.path.isabs(out_path):
        out_path = os.path.join(work_root, out_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    save_json(summary, out_path)
    meta_path = write_artifact_meta(
        artifact_path=out_path,
        tool="eval",
        args_dict=vars(args),
        inputs={"pred_path": pred_path, "gt_path": gt_path},
        summary={"num_frames": int(num_frames), "num_boxes": int(num_boxes), "num_tracks": int(len(track_ids))},
        config_path=os.path.join(ROOT, args.det_cfg) if not os.path.isabs(args.det_cfg) else args.det_cfg,
    )
    print("[eval] summary:", summary)
    print(f"[eval] saved to {out_path}")
    print(f"[eval] metadata saved to {meta_path}")


if __name__ == "__main__":
    main()
