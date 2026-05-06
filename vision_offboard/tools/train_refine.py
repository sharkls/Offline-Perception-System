#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vision_offboard.common.box_ops import bev_iou_approx_xywh, wrap_yaw
from vision_offboard.common.io import load_pkl, save_pkl
from vision_offboard.common.runtime import resolve_work_root, write_artifact_meta

try:
    import torch
    import torch.nn as nn
except Exception:  # pragma: no cover - fallback path
    torch = None
    nn = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", default="configs/refine/grm.yaml")
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--object-data", default="")
    parser.add_argument("--iou-label", default="")
    parser.add_argument("--out", default="", help="Optional checkpoint output path")
    parser.add_argument("--out-root", default="", help="Optional run root. Defaults to repo root.")
    return parser.parse_args()


def parse_stage_cfg(cfg_path: str) -> Tuple[str, Dict]:
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    stage = str(cfg.get("STAGE", "")).strip().lower()
    if stage not in {"grm", "prm", "crm"}:
        raise ValueError(f"Invalid STAGE in {cfg_path}: {stage}")
    return stage, cfg


def iter_objects(object_data: Dict):
    for scene_id, scene_objs in object_data.items():
        for obj_id, obj in scene_objs.items():
            yield scene_id, int(obj_id), obj


def _load_feat(path: str, t: int, default_dim: int = 64) -> np.ndarray:
    if not path or not os.path.exists(path):
        return np.zeros((t, default_dim), dtype=np.float32)
    arr = np.load(path)["feat"].astype(np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.shape[0] == t:
        return arr
    out = np.zeros((t, arr.shape[1]), dtype=np.float32)
    n = min(t, arr.shape[0])
    out[:n] = arr[:n]
    return out


def build_object_features(obj: Dict, default_feat_dim: int = 64) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    boxes = np.asarray(obj["boxes_3d"], dtype=np.float32)
    scores = np.asarray(obj["scores"], dtype=np.float32).reshape(-1, 1)
    label = int(obj.get("label", -1))
    t = boxes.shape[0]
    bev = _load_feat(str(obj.get("bev_obj_feats_path", "")), t=t, default_dim=default_feat_dim)
    roi = _load_feat(str(obj.get("roi_multi_view_feats_path", "")), t=t, default_dim=default_feat_dim)
    label_col = np.full((t, 1), float(label), dtype=np.float32)
    x = np.concatenate([boxes, scores, bev, roi, label_col], axis=1).astype(np.float32)
    return x, boxes, scores.reshape(-1), label


def fit_mean_delta(object_data: Dict, stage: str) -> Tuple[np.ndarray, int, Dict[int, np.ndarray], Dict[int, int]]:
    assert stage in {"grm", "prm"}
    indices = [3, 4, 5, 6] if stage == "grm" else [0, 1, 2, 6, 7, 8]
    deltas = []
    deltas_by_label = defaultdict(list)
    for _, _, obj in iter_objects(object_data):
        boxes = np.asarray(obj["boxes_3d"], dtype=np.float32)
        gt = np.asarray(obj["boxes_gt_3d"], dtype=np.float32)
        matched = np.asarray(obj["matched"]).astype(bool)
        label = int(obj.get("label", -1))
        if boxes.shape != gt.shape:
            continue
        valid = np.where(matched)[0]
        if valid.size == 0:
            continue
        for idx in valid.tolist():
            d = gt[idx, indices] - boxes[idx, indices]
            d = d.astype(np.float32)
            d[3] = wrap_yaw(np.array([d[3]], dtype=np.float32))[0]
            deltas.append(d)
            deltas_by_label[label].append(d)
    if not deltas:
        return np.zeros((len(indices),), dtype=np.float32), 0, {}, {}
    arr = np.stack(deltas, axis=0)
    per_class_mean_delta = {}
    per_class_samples = {}
    for label, label_deltas in deltas_by_label.items():
        label_arr = np.stack(label_deltas, axis=0)
        per_class_mean_delta[int(label)] = np.mean(label_arr, axis=0).astype(np.float32)
        per_class_samples[int(label)] = int(label_arr.shape[0])
    return np.mean(arr, axis=0).astype(np.float32), int(arr.shape[0]), per_class_mean_delta, per_class_samples


def compute_iou_label_from_object_data(object_data: Dict) -> Dict:
    iou_label = {}
    for scene_id, scene_objs in object_data.items():
        iou_label[scene_id] = {}
        for obj_id, obj in scene_objs.items():
            boxes = np.asarray(obj["boxes_3d"], dtype=np.float32)
            gt = np.asarray(obj["boxes_gt_3d"], dtype=np.float32)
            matched = np.asarray(obj["matched"]).astype(bool)
            out = np.zeros((boxes.shape[0],), dtype=np.float32)
            for i in range(boxes.shape[0]):
                if matched[i]:
                    out[i] = float(bev_iou_approx_xywh(boxes[i], gt[i]))
            iou_label[scene_id][int(obj_id)] = out
    return iou_label


def fit_crm_linear(object_data: Dict, iou_label: Dict) -> Dict:
    scores = []
    labels = []
    for scene_id, obj_id, obj in iter_objects(object_data):
        s = np.asarray(obj["scores"], dtype=np.float32)
        y = np.asarray(iou_label.get(scene_id, {}).get(obj_id, np.zeros_like(s)), dtype=np.float32)
        if y.shape != s.shape:
            y = np.zeros_like(s)
        scores.append(s)
        labels.append(y)
    if not scores:
        return {"score_bias": 0.0, "score_scale": 1.0, "iou_prior": 0.1, "samples": 0}
    x = np.concatenate(scores, axis=0).astype(np.float32)
    y = np.concatenate(labels, axis=0).astype(np.float32)
    prior = float(np.clip(np.mean(y), 1e-3, 1.0))
    centered = y - x
    return {
        "score_bias": float(np.mean(centered)),
        "score_scale": 1.0,
        "iou_prior": prior,
        "samples": int(x.shape[0]),
    }


def build_training_set(
    object_data: Dict,
    stage: str,
    iou_label: Optional[Dict],
    default_feat_dim: int,
) -> Tuple[np.ndarray, np.ndarray]:
    x_rows: List[np.ndarray] = []
    y_rows: List[np.ndarray] = []
    if stage in {"grm", "prm"}:
        tgt_idx = [3, 4, 5, 6] if stage == "grm" else [0, 1, 2, 6, 7, 8]
        for scene_id, obj_id, obj in iter_objects(object_data):
            x_obj, boxes, _, _ = build_object_features(obj, default_feat_dim=default_feat_dim)
            gt = np.asarray(obj["boxes_gt_3d"], dtype=np.float32)
            matched = np.asarray(obj["matched"]).astype(bool)
            valid = np.where(matched)[0]
            for i in valid.tolist():
                if i >= gt.shape[0]:
                    continue
                d = gt[i, tgt_idx] - boxes[i, tgt_idx]
                d = np.asarray(d, dtype=np.float32)
                d[3] = wrap_yaw(np.array([d[3]], dtype=np.float32))[0]
                x_rows.append(x_obj[i])
                y_rows.append(d)
    else:
        if iou_label is None:
            iou_label = {}
        for scene_id, obj_id, obj in iter_objects(object_data):
            x_obj, _, scores, _ = build_object_features(obj, default_feat_dim=default_feat_dim)
            iou = np.asarray(iou_label.get(scene_id, {}).get(obj_id, np.zeros_like(scores)), dtype=np.float32).reshape(-1)
            n = min(x_obj.shape[0], iou.shape[0], scores.shape[0])
            if n <= 0:
                continue
            score_target = np.clip(scores[:n], 0.0, 1.0).astype(np.float32)
            iou_target = np.clip(iou[:n], 0.0, 1.0).astype(np.float32)
            y = np.stack([score_target, iou_target], axis=1).astype(np.float32)
            x_rows.extend([x_obj[i] for i in range(n)])
            y_rows.extend([y[i] for i in range(n)])
    if not x_rows:
        out_dim = 4 if stage == "grm" else 6 if stage == "prm" else 2
        return np.zeros((0, 1), dtype=np.float32), np.zeros((0, out_dim), dtype=np.float32)
    x = np.stack(x_rows, axis=0).astype(np.float32)
    y = np.stack(y_rows, axis=0).astype(np.float32)
    return x, y


def build_mlp(input_dim: int, hidden_dim: int, output_dim: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, output_dim),
    )


def train_mlp(x: np.ndarray, y: np.ndarray, *, hidden_dim: int, epochs: int, lr: float, batch_size: int, seed: int, stage: str):
    assert torch is not None and nn is not None
    torch.manual_seed(seed)
    model = build_mlp(input_dim=x.shape[1], hidden_dim=hidden_dim, output_dim=y.shape[1])
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    x_t = torch.from_numpy(x.astype(np.float32))
    y_t = torch.from_numpy(y.astype(np.float32))
    n = x_t.shape[0]
    bs = max(1, int(batch_size))
    final_loss = 0.0
    for _ in range(max(1, int(epochs))):
        perm = torch.randperm(n)
        for start in range(0, n, bs):
            idx = perm[start : start + bs]
            xb = x_t[idx]
            yb = y_t[idx]
            pred = model(xb)
            if stage == "crm":
                score_reg = torch.sigmoid(pred[:, 0:1])
                iou_reg = torch.sigmoid(pred[:, 1:2])
                loss = ((score_reg - yb[:, 0:1]) ** 2).mean() + ((iou_reg - yb[:, 1:2]) ** 2).mean()
            else:
                loss = ((pred - yb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            final_loss = float(loss.detach().cpu().item())
    state = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    return state, final_loss


def main() -> None:
    args = parse_args()
    work_root = resolve_work_root(ROOT, args.out_root)
    cfg_path = os.path.join(ROOT, args.cfg) if not os.path.isabs(args.cfg) else args.cfg
    stage, cfg = parse_stage_cfg(cfg_path)
    train_cfg = cfg.get("TRAIN", {}) if isinstance(cfg.get("TRAIN", {}), dict) else {}
    model_type = str(train_cfg.get("MODEL_TYPE", "mlp")).strip().lower()
    hidden_dim = int(train_cfg.get("HIDDEN_DIM", 128))
    epochs = int(train_cfg.get("EPOCHS", 60))
    lr = float(train_cfg.get("LR", 1e-3))
    batch_size = int(train_cfg.get("BATCH_SIZE", 256))
    seed = int(train_cfg.get("SEED", 42))
    default_feat_dim = int(train_cfg.get("DEFAULT_FEAT_DIM", 64))

    if args.object_data and not os.path.isabs(args.object_data):
        args.object_data = os.path.join(work_root, args.object_data)
    if args.iou_label and not os.path.isabs(args.iou_label):
        args.iou_label = os.path.join(work_root, args.iou_label)
    if args.out and not os.path.isabs(args.out):
        args.out = os.path.join(work_root, args.out)
    object_data_path = args.object_data or os.path.join(work_root, "data", "refine", f"object_data_{args.split}.pkl")
    object_data = load_pkl(object_data_path)
    iou_label_path = args.iou_label or os.path.join(work_root, "data", "refine", f"iou_label_{args.split}.pkl")
    iou_label = None
    if stage == "crm":
        if os.path.exists(iou_label_path):
            iou_label = load_pkl(iou_label_path)
        else:
            iou_label = compute_iou_label_from_object_data(object_data)
            print(
                f"[train_refine] warning: iou label file not found, using fallback labels from object_data: {iou_label_path}"
            )

    ckpt = {
        "stage": stage,
        "model_type": model_type,
        "object_data_path": object_data_path,
        "default_feat_dim": int(default_feat_dim),
    }

    # Keep legacy stats for compatibility and fallback.
    if stage in {"grm", "prm"}:
        mean_delta, n, per_class_mean_delta, per_class_samples = fit_mean_delta(object_data, stage)
        ckpt["mean_delta"] = mean_delta
        ckpt["train_samples"] = n
        ckpt["per_class_mean_delta"] = per_class_mean_delta
        ckpt["per_class_samples"] = per_class_samples
    else:
        ckpt.update(fit_crm_linear(object_data, iou_label or {}))

    trained_with_mlp = False
    if model_type == "mlp" and torch is not None and nn is not None:
        x, y = build_training_set(object_data, stage=stage, iou_label=iou_label, default_feat_dim=default_feat_dim)
        if x.shape[0] > 0:
            state_dict, final_loss = train_mlp(
                x,
                y,
                hidden_dim=hidden_dim,
                epochs=epochs,
                lr=lr,
                batch_size=batch_size,
                seed=seed,
                stage=stage,
            )
            ckpt.update(
                {
                    "model_type": "mlp",
                    "state_dict": state_dict,
                    "input_dim": int(x.shape[1]),
                    "output_dim": int(y.shape[1]),
                    "hidden_dim": int(hidden_dim),
                    "epochs": int(epochs),
                    "lr": float(lr),
                    "batch_size": int(batch_size),
                    "seed": int(seed),
                    "train_samples": int(x.shape[0]),
                    "train_loss_last": float(final_loss),
                }
            )
            trained_with_mlp = True
        else:
            print("[train_refine] warning: empty training set for mlp, fallback to legacy checkpoint fields.")
    elif model_type == "mlp":
        print("[train_refine] warning: torch unavailable, fallback to legacy checkpoint fields.")

    out_path = args.out or os.path.join(work_root, "checkpoints", f"{stage}_model.pth")
    save_pkl(ckpt, out_path)
    meta_path = write_artifact_meta(
        artifact_path=out_path,
        tool="train_refine",
        args_dict=vars(args),
        inputs={"object_data_path": object_data_path, "iou_label_path": iou_label_path if stage == "crm" else ""},
        summary={
            "stage": stage,
            "model_type": ckpt.get("model_type", "legacy"),
            "train_samples": int(ckpt.get("train_samples", 0)),
            "trained_with_mlp": bool(trained_with_mlp),
        },
        config_path=cfg_path,
    )
    print(f"[train_refine] stage={stage} saved checkpoint to {out_path}")
    print(f"[train_refine] metadata saved to {meta_path}")
    if "train_samples" in ckpt:
        print(f"[train_refine] train_samples={ckpt['train_samples']}")
    if stage in {"grm", "prm"} and ckpt.get("per_class_samples"):
        cls_stat = ", ".join([f"{k}:{v}" for k, v in sorted(ckpt["per_class_samples"].items())])
        print(f"[train_refine] per_class_samples={{{cls_stat}}}")
    if stage == "crm":
        print(
            f"[train_refine] crm_samples={ckpt.get('samples', 0)} "
            f"iou_prior={float(ckpt.get('iou_prior', 0.0)):.4f} bias={float(ckpt.get('score_bias', 0.0)):.4f}"
        )


if __name__ == "__main__":
    main()
