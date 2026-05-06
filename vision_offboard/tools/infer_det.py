#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import importlib
import os
import sys
import types
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vision_offboard.common.box_ops import bev_iou_approx_xywh, transform_ego_to_global, wrap_yaw
from vision_offboard.common.io import load_pkl, save_pkl
from vision_offboard.common.runtime import resolve_work_root, write_artifact_meta
from vision_offboard.common.schema import FrameDet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", default="configs/det/bevformer_base.yaml")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--backend", default="mock", choices=["mock", "bevformer"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--allow-mock-fallback", action="store_true")
    parser.add_argument("--mock", action="store_true", help="Deprecated alias for --backend mock")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0, help="Optional limit for quick debug runs")
    parser.add_argument("--resume", action="store_true", help="Append to existing output file if present")
    parser.add_argument("--save-every", type=int, default=20, help="Incremental save cadence; 0 disables periodic saves")
    parser.add_argument("--out-root", default="", help="Optional run root. Defaults to repo root.")
    return parser.parse_args()


def install_legacy_openmmlab_shims() -> None:
    # Compatibility layer for legacy BEVFormer code paths on newer OpenMMLab stacks.
    import mmcv
    if str(getattr(mmcv, "__version__", "")).startswith("2.2."):
        mmcv.__version__ = "2.1.0"
    if not hasattr(mmcv, "jit"):
        def _jit(*args, **kwargs):
            def _wrap(func):
                return func
            return _wrap
        mmcv.jit = _jit
    if not hasattr(mmcv, "ConfigDict"):
        from mmengine.config import ConfigDict
        mmcv.ConfigDict = ConfigDict
    if not hasattr(mmcv, "build_from_cfg"):
        from mmengine.registry import build_from_cfg
        mmcv.build_from_cfg = build_from_cfg
    if not hasattr(mmcv, "deprecated_api_warning"):
        def _deprecated_api_warning(*args, **kwargs):
            def _wrap(func):
                return func
            return _wrap
        mmcv.deprecated_api_warning = _deprecated_api_warning
    import mmcv.cnn as mmcv_cnn
    if not hasattr(mmcv_cnn, "bias_init_with_prob"):
        from mmengine.model import bias_init_with_prob
        mmcv_cnn.bias_init_with_prob = bias_init_with_prob
    if not hasattr(mmcv_cnn, "xavier_init"):
        from mmengine.model import xavier_init
        mmcv_cnn.xavier_init = xavier_init
    if not hasattr(mmcv_cnn, "constant_init"):
        from mmengine.model import constant_init
        mmcv_cnn.constant_init = constant_init
    import mmcv.utils as mmcv_utils
    if not hasattr(mmcv_utils, "TORCH_VERSION"):
        import torch
        mmcv_utils.TORCH_VERSION = torch.__version__
    if not hasattr(mmcv_utils, "digit_version"):
        from mmengine.utils import digit_version
        mmcv_utils.digit_version = digit_version
    if not hasattr(mmcv_utils, "ConfigDict"):
        from mmengine.config import ConfigDict
        mmcv_utils.ConfigDict = ConfigDict
    if not hasattr(mmcv_utils, "build_from_cfg"):
        from mmengine.registry import build_from_cfg
        mmcv_utils.build_from_cfg = build_from_cfg
    if not hasattr(mmcv_utils, "deprecated_api_warning"):
        def _deprecated_api_warning(*args, **kwargs):
            def _wrap(func):
                return func
            return _wrap
        mmcv_utils.deprecated_api_warning = _deprecated_api_warning
    if not hasattr(mmcv_utils, "to_2tuple"):
        def _to_2tuple(x):
            return (x, x) if not isinstance(x, tuple) else x
        mmcv_utils.to_2tuple = _to_2tuple
    if "mmcv.cnn.bricks.registry" not in sys.modules:
        from mmdet3d import registry as mmdet3d_registry_for_bricks
        bricks_registry_mod = types.ModuleType("mmcv.cnn.bricks.registry")
        shared = mmdet3d_registry_for_bricks.MODELS
        bricks_registry_mod.ATTENTION = shared
        bricks_registry_mod.FEEDFORWARD_NETWORK = shared
        bricks_registry_mod.POSITIONAL_ENCODING = shared
        bricks_registry_mod.TRANSFORMER_LAYER = shared
        bricks_registry_mod.TRANSFORMER_LAYER_SEQUENCE = shared
        sys.modules["mmcv.cnn.bricks.registry"] = bricks_registry_mod

    # mmcv.runner shim
    if "mmcv.runner" not in sys.modules:
        from mmengine.model import BaseModule
        from mmengine.runner import load_checkpoint
        import torch.nn as nn

        runner_mod = types.ModuleType("mmcv.runner")
        runner_mod.BaseModule = BaseModule
        runner_mod.load_checkpoint = load_checkpoint

        def _no_op_decorator(*args, **kwargs):
            def _wrap(func):
                return func
            return _wrap

        class _LegacyEvalHook:  # pragma: no cover - train-time shim
            pass

        class _LegacyDistEvalHook(_LegacyEvalHook):  # pragma: no cover - train-time shim
            pass

        runner_mod.force_fp32 = _no_op_decorator
        runner_mod.auto_fp16 = _no_op_decorator
        runner_mod.EvalHook = _LegacyEvalHook
        runner_mod.DistEvalHook = _LegacyDistEvalHook
        sys.modules["mmcv.runner"] = runner_mod

        base_module_mod = types.ModuleType("mmcv.runner.base_module")
        base_module_mod.BaseModule = BaseModule
        base_module_mod.ModuleList = nn.ModuleList
        base_module_mod.Sequential = nn.Sequential
        sys.modules["mmcv.runner.base_module"] = base_module_mod

    # mmcv.parallel shim
    if "mmcv.parallel" not in sys.modules:
        from mmengine.dataset import pseudo_collate

        parallel_mod = types.ModuleType("mmcv.parallel")

        class DataContainer:  # pragma: no cover - container shim
            def __init__(self, data, stack=False, cpu_only=False):
                self.data = data
                self.stack = stack
                self.cpu_only = cpu_only

        def _legacy_collate(batch, samples_per_gpu=1):
            return pseudo_collate(batch)

        def _legacy_scatter(data, devices):
            return [data]

        parallel_mod.collate = _legacy_collate
        parallel_mod.scatter = _legacy_scatter
        parallel_mod.DataContainer = DataContainer
        sys.modules["mmcv.parallel"] = parallel_mod
        data_container_mod = types.ModuleType("mmcv.parallel.data_container")
        data_container_mod.DataContainer = DataContainer
        sys.modules["mmcv.parallel.data_container"] = data_container_mod

    # mmdet.core shim
    if "mmdet.core" not in sys.modules:
        from mmdet.models.task_modules import BaseBBoxCoder, build_match_cost
        from mmdet.models.task_modules.assigners import AssignResult, BaseAssigner
        from mmdet.models.utils import multi_apply
        from mmdet3d import registry as mmdet3d_registry_for_core
        from mmdet.structures.mask.utils import encode_mask_results
        from mmdet.utils import reduce_mean

        core_mod = types.ModuleType("mmdet.core")
        core_mod.multi_apply = multi_apply
        core_mod.reduce_mean = reduce_mean
        core_mod.encode_mask_results = encode_mask_results

        class _LegacyEvalHook:  # pragma: no cover - train-time shim
            pass

        class _LegacyDistEvalHook(_LegacyEvalHook):  # pragma: no cover - train-time shim
            pass

        core_mod.EvalHook = _LegacyEvalHook

        bbox_mod = types.ModuleType("mmdet.core.bbox")
        bbox_mod.BaseBBoxCoder = BaseBBoxCoder

        bbox_builder_mod = types.ModuleType("mmdet.core.bbox.builder")
        bbox_builder_mod.BBOX_ASSIGNERS = mmdet3d_registry_for_core.TASK_UTILS
        bbox_builder_mod.BBOX_CODERS = mmdet3d_registry_for_core.TASK_UTILS

        assigners_mod = types.ModuleType("mmdet.core.bbox.assigners")
        assigners_mod.AssignResult = AssignResult
        assigners_mod.BaseAssigner = BaseAssigner

        match_costs_mod = types.ModuleType("mmdet.core.bbox.match_costs")
        match_costs_mod.build_match_cost = build_match_cost

        match_costs_builder_mod = types.ModuleType("mmdet.core.bbox.match_costs.builder")
        match_costs_builder_mod.MATCH_COST = mmdet3d_registry_for_core.TASK_UTILS

        evaluation_mod = types.ModuleType("mmdet.core.evaluation")
        eval_hooks_mod = types.ModuleType("mmdet.core.evaluation.eval_hooks")
        eval_hooks_mod.DistEvalHook = _LegacyDistEvalHook

        sys.modules["mmdet.core"] = core_mod
        sys.modules["mmdet.core.bbox"] = bbox_mod
        sys.modules["mmdet.core.bbox.builder"] = bbox_builder_mod
        sys.modules["mmdet.core.bbox.assigners"] = assigners_mod
        sys.modules["mmdet.core.bbox.match_costs"] = match_costs_mod
        sys.modules["mmdet.core.bbox.match_costs.builder"] = match_costs_builder_mod
        sys.modules["mmdet.core.evaluation"] = evaluation_mod
        sys.modules["mmdet.core.evaluation.eval_hooks"] = eval_hooks_mod

    # mmdet/mmdet3d legacy export shim
    from mmdet import registry as mmdet_registry
    from mmdet3d import registry as mmdet3d_registry
    legacy_model_registry = mmdet3d_registry.MODELS
    for name, module in mmdet_registry.MODELS.module_dict.items():
        if name not in legacy_model_registry.module_dict:
            try:
                legacy_model_registry.register_module(module=module)
            except Exception:
                pass
    try:
        from mmdet.models.layers.transformer.detr_layers import DetrTransformerDecoderLayer
        if "DetrTransformerDecoderLayer" not in legacy_model_registry.module_dict:
            legacy_model_registry.register_module(module=DetrTransformerDecoderLayer)
    except Exception:
        pass
    import importlib
    mmdet_models = importlib.import_module("mmdet.models")
    mmdet_datasets = importlib.import_module("mmdet.datasets")
    for legacy_name in ("HEADS", "DETECTORS", "BACKBONES", "NECKS"):
        if not hasattr(mmdet_models, legacy_name):
            setattr(mmdet_models, legacy_name, legacy_model_registry)
    if not hasattr(mmdet_datasets, "DATASETS"):
        setattr(mmdet_datasets, "DATASETS", mmdet3d_registry.DATASETS)
    if not hasattr(mmdet_datasets, "PIPELINES"):
        setattr(mmdet_datasets, "PIPELINES", mmdet3d_registry.TRANSFORMS)
    if "mmdet.datasets.builder" not in sys.modules:
        d_builder_mod = types.ModuleType("mmdet.datasets.builder")
        d_builder_mod.DATASETS = mmdet3d_registry.DATASETS
        d_builder_mod.PIPELINES = mmdet3d_registry.TRANSFORMS
        sys.modules["mmdet.datasets.builder"] = d_builder_mod
    if "mmdet.datasets.pipelines" not in sys.modules:
        from mmdet.datasets.transforms.formatting import to_tensor
        d_pipelines_mod = types.ModuleType("mmdet.datasets.pipelines")
        d_pipelines_mod.to_tensor = to_tensor
        sys.modules["mmdet.datasets.pipelines"] = d_pipelines_mod

    if "mmdet.models.builder" not in sys.modules:
        m_builder = types.ModuleType("mmdet.models.builder")
        m_builder.HEADS = legacy_model_registry
        m_builder.DETECTORS = legacy_model_registry
        m_builder.BACKBONES = legacy_model_registry
        m_builder.NECKS = legacy_model_registry
        m_builder.build_head = lambda cfg: legacy_model_registry.build(cfg)
        m_builder.build_backbone = lambda cfg: legacy_model_registry.build(cfg)
        m_builder.build_neck = lambda cfg: legacy_model_registry.build(cfg)
        sys.modules["mmdet.models.builder"] = m_builder

    if "mmdet.models.utils.transformer" not in sys.modules:
        from mmdet.models.layers.transformer.utils import inverse_sigmoid
        m_transformer = types.ModuleType("mmdet.models.utils.transformer")
        m_transformer.inverse_sigmoid = inverse_sigmoid
        sys.modules["mmdet.models.utils.transformer"] = m_transformer

    if "mmdet.models.utils.builder" not in sys.modules:
        m_utils_builder = types.ModuleType("mmdet.models.utils.builder")
        m_utils_builder.TRANSFORMER = legacy_model_registry
        m_utils_builder.build_transformer = lambda cfg: legacy_model_registry.build(cfg)
        sys.modules["mmdet.models.utils.builder"] = m_utils_builder

    # mmdet2-style DETRHead shim for legacy BEVFormer heads.
    import mmdet.models.dense_heads as mmdet_dense_heads
    if not getattr(mmdet_dense_heads, "_legacy_detr_head_patched", False):
        from mmengine.model import BaseModule
        from mmcv.cnn.bricks.transformer import build_positional_encoding

        class LegacyDETRHead(BaseModule):  # pragma: no cover - compatibility shim
            def __init__(self,
                         num_query=100,
                         num_classes=10,
                         in_channels=256,
                         transformer=None,
                         num_reg_fcs=2,
                         positional_encoding=None,
                         loss_cls=None,
                         train_cfg=None,
                         test_cfg=None,
                         **kwargs):
                super().__init__()
                self.num_query = int(num_query)
                self.num_classes = int(num_classes)
                self.cls_out_channels = self.num_classes
                self.embed_dims = int(transformer.get("embed_dims", in_channels)) if isinstance(transformer, dict) else int(in_channels)
                self.num_reg_fcs = int(num_reg_fcs)
                self.train_cfg = train_cfg
                self.test_cfg = test_cfg
                pos_cfg = positional_encoding or dict(type="SinePositionalEncoding", num_feats=self.embed_dims // 2, normalize=True)
                self.positional_encoding = build_positional_encoding(pos_cfg)
                self.loss_cls = types.SimpleNamespace(use_sigmoid=True) if loss_cls is None else loss_cls
                self.transformer = legacy_model_registry.build(transformer) if isinstance(transformer, dict) else transformer
                if hasattr(self, "_init_layers"):
                    self._init_layers()

        mmdet_dense_heads.DETRHead = LegacyDETRHead
        mmdet_dense_heads._legacy_detr_head_patched = True

    # mmdet3d legacy path shim
    from mmdet3d.structures.ops import bbox3d2result
    if "mmdet3d.models.builder" not in sys.modules:
        d_builder = types.ModuleType("mmdet3d.models.builder")
        d_builder.build_head = lambda cfg: mmdet3d_registry.MODELS.build(cfg)
        d_builder.build_backbone = lambda cfg: mmdet3d_registry.MODELS.build(cfg)
        d_builder.build_neck = lambda cfg: mmdet3d_registry.MODELS.build(cfg)
        sys.modules["mmdet3d.models.builder"] = d_builder

    if "mmdet3d.core" not in sys.modules:
        d_core = types.ModuleType("mmdet3d.core")
        d_core.bbox3d2result = bbox3d2result
        sys.modules["mmdet3d.core"] = d_core

    from mmdet3d.structures import BaseInstance3DBoxes, get_box_type
    from mmdet3d.structures.points import BasePoints
    if "mmdet3d.core.bbox" not in sys.modules:
        d_core_bbox = types.ModuleType("mmdet3d.core.bbox")
        d_core_bbox.BaseInstance3DBoxes = BaseInstance3DBoxes
        d_core_bbox.get_box_type = get_box_type
        sys.modules["mmdet3d.core.bbox"] = d_core_bbox
    if "mmdet3d.core.points" not in sys.modules:
        d_core_points = types.ModuleType("mmdet3d.core.points")
        d_core_points.BasePoints = BasePoints
        sys.modules["mmdet3d.core.points"] = d_core_points

    if "mmdet3d.core.bbox.coders" not in sys.modules:
        d_core_bbox_coders = types.ModuleType("mmdet3d.core.bbox.coders")
        d_core_bbox_coders.build_bbox_coder = lambda cfg: mmdet3d_registry.TASK_UTILS.build(cfg)
        sys.modules["mmdet3d.core.bbox.coders"] = d_core_bbox_coders

    # mmdet3d transform compatibility shim for legacy 0.x pipelines.
    from mmdet3d import registry as mmdet3d_registry_for_transforms
    if "DefaultFormatBundle3D" not in mmdet3d_registry_for_transforms.TRANSFORMS.module_dict:
        from mmcv.parallel import DataContainer as DC
        from mmdet.datasets.pipelines import to_tensor

        @mmdet3d_registry_for_transforms.TRANSFORMS.register_module(name="DefaultFormatBundle3D", force=True)
        class LegacyDefaultFormatBundle3D:  # pragma: no cover - compatibility shim
            def __init__(self, class_names=None, with_gt=True, with_label=True):
                self.class_names = class_names or []
                self.with_gt = with_gt
                self.with_label = with_label

            def __call__(self, results):
                if "img" in results:
                    imgs = results["img"]
                    if isinstance(imgs, list):
                        imgs = [np.transpose(img, (2, 0, 1)) if img.ndim == 3 else img for img in imgs]
                        imgs = np.ascontiguousarray(np.stack(imgs, axis=0))
                    elif isinstance(imgs, np.ndarray) and imgs.ndim == 3:
                        imgs = np.ascontiguousarray(np.transpose(imgs, (2, 0, 1)))
                    results["img"] = DC(to_tensor(imgs), stack=True)

                if self.with_gt and "gt_bboxes_3d" in results and not isinstance(results["gt_bboxes_3d"], DC):
                    results["gt_bboxes_3d"] = DC(results["gt_bboxes_3d"], cpu_only=True)
                if self.with_label and "gt_labels_3d" in results and not isinstance(results["gt_labels_3d"], DC):
                    results["gt_labels_3d"] = DC(to_tensor(results["gt_labels_3d"]))
                if "gt_labels" in results and not isinstance(results["gt_labels"], DC):
                    results["gt_labels"] = DC(to_tensor(results["gt_labels"]))
                return results


def stable_sort_infos(infos: List[Dict]) -> List[Dict]:
    return sorted(infos, key=lambda x: (x["scene_id"], int(x["frame_id"])))


def mock_detector(info: Dict) -> Dict[str, np.ndarray]:
    # deterministic pseudo detections for smoke test
    seed = abs(hash((info["scene_id"], int(info["frame_id"])))) % (2**32)
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 4))
    boxes = np.zeros((n, 9), dtype=np.float32)
    boxes[:, 0] = rng.uniform(-30, 30, size=n)
    boxes[:, 1] = rng.uniform(-30, 30, size=n)
    boxes[:, 2] = rng.uniform(-1, 3, size=n)
    boxes[:, 3] = rng.uniform(1.5, 5.0, size=n)
    boxes[:, 4] = rng.uniform(1.2, 2.5, size=n)
    boxes[:, 5] = rng.uniform(1.2, 2.5, size=n)
    boxes[:, 6] = rng.uniform(-np.pi, np.pi, size=n)
    boxes[:, 7] = rng.uniform(-2, 2, size=n)
    boxes[:, 8] = rng.uniform(-2, 2, size=n)
    scores = rng.uniform(0.3, 0.95, size=n).astype(np.float32)
    labels = rng.integers(0, 3, size=n, dtype=np.int32)
    return {"boxes_3d": boxes, "scores": scores, "labels": labels}


def normalize_precomputed_frame(frame: Dict) -> Dict[str, np.ndarray]:
    return {
        "boxes_3d": np.asarray(frame.get("boxes_3d", np.zeros((0, 9), dtype=np.float32)), dtype=np.float32),
        "scores": np.asarray(
            frame.get("scores", frame.get("scores_3d", np.zeros((0,), dtype=np.float32))),
            dtype=np.float32,
        ),
        "labels": np.asarray(
            frame.get("labels", frame.get("labels_3d", np.zeros((0,), dtype=np.int32))),
            dtype=np.int32,
        ),
    }


def build_precomputed_index(path: str) -> Dict[Tuple[str, int], Dict[str, np.ndarray]]:
    raw = load_pkl(path)
    if not isinstance(raw, list):
        raise TypeError(f"PRECOMPUTED_DET_PKL must be list[frame_dict], got {type(raw)}")
    out: Dict[Tuple[str, int], Dict[str, np.ndarray]] = {}
    for fr in raw:
        key = (str(fr["scene_id"]), int(fr["frame_id"]))
        out[key] = normalize_precomputed_frame(fr)
    return out


def resolve_third_party_root(cfg: Dict) -> str:
    third_party_root = str(cfg.get("THIRD_PARTY_ROOT", "./third_party/BEVFormer")).strip()
    if not os.path.isabs(third_party_root):
        third_party_root = os.path.join(ROOT, third_party_root)
    return os.path.abspath(third_party_root)


def resolve_bevformer_paths(cfg: Dict) -> Tuple[str, str, str]:
    third_party_root = resolve_third_party_root(cfg)
    config_rel = str(cfg.get("CONFIG_PATH", "")).strip()
    ckpt_rel = str(cfg.get("CKPT_PATH", "")).strip()
    if not config_rel or not ckpt_rel:
        raise ValueError("Missing CONFIG_PATH/CKPT_PATH.")
    config_path = config_rel if os.path.isabs(config_rel) else os.path.join(third_party_root, config_rel)
    ckpt_path = ckpt_rel if os.path.isabs(ckpt_rel) else os.path.join(third_party_root, ckpt_rel)
    return third_party_root, os.path.abspath(config_path), os.path.abspath(ckpt_path)


def load_precomputed_if_any(cfg: Dict, work_root: str) -> Optional[Dict[Tuple[str, int], Dict[str, np.ndarray]]]:
    precomputed_rel = str(cfg.get("PRECOMPUTED_DET_PKL", "")).strip()
    if precomputed_rel:
        precomputed_path = precomputed_rel if os.path.isabs(precomputed_rel) else os.path.join(work_root, precomputed_rel)
        if not os.path.exists(precomputed_path):
            raise FileNotFoundError(f"PRECOMPUTED_DET_PKL not found: {precomputed_path}")
        return build_precomputed_index(precomputed_path)
    return None


def rotmat_to_quat_wxyz(rot: np.ndarray) -> np.ndarray:
    m = np.asarray(rot, dtype=np.float64)
    t = float(np.trace(m))
    if t > 0.0:
        s = np.sqrt(t + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif (m[0, 0] > m[1, 1]) and (m[0, 0] > m[2, 2]):
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float32)
    q /= np.linalg.norm(q) + 1e-6
    return q


def yaw_from_rotmat(rot: np.ndarray) -> float:
    return float(np.arctan2(float(rot[1, 0]), float(rot[0, 0])))


def quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float32).reshape(-1)
    if arr.shape[0] != 4:
        raise ValueError(f"Quaternion must be [4], got {arr.shape}")
    w, x, y, z = arr
    n = float(np.linalg.norm(arr))
    if n < 1e-8:
        return np.eye(3, dtype=np.float32)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def build_se3(rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = np.asarray(rot, dtype=np.float32)
    T[:3, 3] = np.asarray(trans, dtype=np.float32).reshape(3)
    return T


def resolve_lidar2ego_pose(info: Dict) -> Optional[np.ndarray]:
    if "lidar2ego" in info:
        arr = np.asarray(info["lidar2ego"], dtype=np.float32)
        if arr.shape == (4, 4):
            return arr
    if "lidar2ego_rotation" in info and "lidar2ego_translation" in info:
        rot = quat_wxyz_to_rotmat(np.asarray(info["lidar2ego_rotation"], dtype=np.float32))
        trans = np.asarray(info["lidar2ego_translation"], dtype=np.float32)
        return build_se3(rot, trans)
    return None


def build_can_bus(ego_pose: np.ndarray) -> np.ndarray:
    pose = np.asarray(ego_pose, dtype=np.float32)
    can_bus = np.zeros((18,), dtype=np.float32)
    can_bus[:3] = pose[:3, 3]
    can_bus[3:7] = rotmat_to_quat_wxyz(pose[:3, :3])
    yaw = yaw_from_rotmat(pose[:3, :3])
    patch_angle = float(np.degrees(yaw))
    if patch_angle < 0:
        patch_angle += 360.0
    can_bus[-2] = float(np.radians(patch_angle))
    can_bus[-1] = patch_angle
    return can_bus


def camera_names_from_info(info: Dict) -> List[str]:
    if "camera_order" in info and isinstance(info["camera_order"], list) and info["camera_order"]:
        return [str(x) for x in info["camera_order"]]
    if "image_paths" in info and isinstance(info["image_paths"], dict):
        return [str(k) for k in info["image_paths"].keys()]
    if "cam_intrinsics" in info and isinstance(info["cam_intrinsics"], dict):
        return [str(k) for k in info["cam_intrinsics"].keys()]
    if "cam_extrinsics" in info and isinstance(info["cam_extrinsics"], dict):
        return [str(k) for k in info["cam_extrinsics"].keys()]
    return []


def build_camera_paths(info: Dict, camera_names: List[str]) -> List[str]:
    if "img_filename" in info and isinstance(info["img_filename"], list):
        return [str(x) for x in info["img_filename"]]
    if "image_paths" in info and isinstance(info["image_paths"], list):
        return [str(x) for x in info["image_paths"]]
    if "image_paths" in info and isinstance(info["image_paths"], dict):
        return [str(info["image_paths"][k]) for k in camera_names]
    raise KeyError("Missing image paths. Expect `image_paths` dict/list or `img_filename` list in infos.")


def to_4x4_intrinsic(k: np.ndarray) -> np.ndarray:
    arr = np.asarray(k, dtype=np.float32)
    if arr.shape == (3, 3):
        out = np.eye(4, dtype=np.float32)
        out[:3, :3] = arr
        return out
    if arr.shape == (4, 4):
        return arr.astype(np.float32)
    raise ValueError(f"Unsupported intrinsic shape: {arr.shape}")


def resolve_lidar2img(info: Dict, camera_names: List[str], cfg: Dict) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    if "lidar2img" in info:
        raw = info["lidar2img"]
        if isinstance(raw, dict):
            lidar2img = [np.asarray(raw[k], dtype=np.float32) for k in camera_names]
        else:
            lidar2img = [np.asarray(x, dtype=np.float32) for x in raw]
        lidar2cam = [x.copy() for x in lidar2img]
        cam_intrinsic = [np.eye(4, dtype=np.float32) for _ in lidar2img]
        return lidar2img, lidar2cam, cam_intrinsic

    cam_intrinsics = info.get("cam_intrinsics", {})
    cam_extrinsics = info.get("cam_extrinsics", {})
    if not isinstance(cam_intrinsics, dict) or not isinstance(cam_extrinsics, dict):
        raise KeyError("Missing `lidar2img` and cannot derive from `cam_intrinsics`/`cam_extrinsics`.")

    mode = str(cfg.get("EXTRINSIC_MODE", "ego_to_cam")).strip().lower()
    ego_pose = np.asarray(info["ego_pose"], dtype=np.float32)

    lidar2img, lidar2cam, cam_intrinsic = [], [], []
    for cam in camera_names:
        k = to_4x4_intrinsic(np.asarray(cam_intrinsics[cam], dtype=np.float32))
        ex = np.asarray(cam_extrinsics[cam], dtype=np.float32)
        if ex.shape != (4, 4):
            raise ValueError(f"cam_extrinsics[{cam}] must be [4,4], got {ex.shape}")

        if mode == "ego_to_cam":
            l2c = ex
        elif mode == "cam_to_ego":
            l2c = np.linalg.inv(ex)
        elif mode == "global_to_cam":
            l2c = ex @ ego_pose
        elif mode == "cam_to_global":
            l2c = np.linalg.inv(ex) @ ego_pose
        else:
            raise ValueError(f"Unsupported EXTRINSIC_MODE: {mode}")

        lidar2cam.append(l2c.astype(np.float32))
        cam_intrinsic.append(k)
        lidar2img.append((k @ l2c).astype(np.float32))
    return lidar2img, lidar2cam, cam_intrinsic


def ensure_box_dim9(boxes: np.ndarray) -> np.ndarray:
    arr = np.asarray(boxes, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((0, 9), dtype=np.float32)
    if arr.ndim != 2:
        arr = arr.reshape(arr.shape[0], -1)
    n, d = arr.shape
    out = np.zeros((n, 9), dtype=np.float32)
    out[:, : min(d, 9)] = arr[:, : min(d, 9)]
    out[:, 6] = wrap_yaw(out[:, 6])
    return out


def apply_bev_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    iou_thresh: float,
    class_aware: bool,
) -> np.ndarray:
    if boxes.shape[0] <= 1:
        return np.arange(boxes.shape[0], dtype=np.int64)
    if iou_thresh <= 0.0:
        return np.arange(boxes.shape[0], dtype=np.int64)

    order = np.argsort(-scores).astype(np.int64)
    keep: List[int] = []
    suppressed = np.zeros((boxes.shape[0],), dtype=np.bool_)

    for i in range(order.shape[0]):
        idx = int(order[i])
        if suppressed[idx]:
            continue
        keep.append(idx)
        for j in range(i + 1, order.shape[0]):
            cand = int(order[j])
            if suppressed[cand]:
                continue
            if class_aware and int(labels[cand]) != int(labels[idx]):
                continue
            iou = bev_iou_approx_xywh(boxes[idx], boxes[cand])
            if iou >= float(iou_thresh):
                suppressed[cand] = True
    return np.asarray(keep, dtype=np.int64)


def parse_bevformer_result(
    result_item: Dict,
    ego_pose: np.ndarray,
    score_thresh: float,
    max_boxes: int,
    convert_to_global: bool,
    box_frame: str = "ego",
    lidar2ego_pose: Optional[np.ndarray] = None,
    bev_nms_enabled: bool = False,
    bev_nms_iou_thresh: float = 0.1,
    bev_nms_class_aware: bool = True,
) -> Dict[str, np.ndarray]:
    boxes_obj = None
    scores_obj = None
    labels_obj = None
    if isinstance(result_item, dict):
        pts = result_item.get("pts_bbox", result_item)
        boxes_obj = pts.get("boxes_3d", pts.get("bboxes_3d", None))
        scores_obj = pts.get("scores_3d", pts.get("scores", None))
        labels_obj = pts.get("labels_3d", pts.get("labels", None))
    elif hasattr(result_item, "pred_instances_3d"):
        pred = result_item.pred_instances_3d
        boxes_obj = getattr(pred, "bboxes_3d", getattr(pred, "boxes_3d", None))
        scores_obj = getattr(pred, "scores_3d", getattr(pred, "scores", None))
        labels_obj = getattr(pred, "labels_3d", getattr(pred, "labels", None))

    if boxes_obj is None or scores_obj is None or labels_obj is None:
        raise TypeError(f"Unsupported BEVFormer result item type: {type(result_item)}")

    if hasattr(boxes_obj, "tensor"):
        boxes = boxes_obj.tensor.detach().cpu().numpy()
    elif hasattr(boxes_obj, "detach"):
        boxes = boxes_obj.detach().cpu().numpy()
    else:
        boxes = np.asarray(boxes_obj, dtype=np.float32)

    if hasattr(scores_obj, "detach"):
        scores = scores_obj.detach().cpu().numpy().astype(np.float32)
    else:
        scores = np.asarray(scores_obj, dtype=np.float32)

    if hasattr(labels_obj, "detach"):
        labels = labels_obj.detach().cpu().numpy().astype(np.int32)
    else:
        labels = np.asarray(labels_obj, dtype=np.int32)

    boxes = ensure_box_dim9(boxes)
    keep = np.where(scores >= float(score_thresh))[0]
    if keep.size > 0:
        order = np.argsort(-scores[keep])
        keep = keep[order]
    if max_boxes > 0:
        keep = keep[:max_boxes]

    boxes = boxes[keep]
    scores = scores[keep]
    labels = labels[keep]
    if bev_nms_enabled and boxes.shape[0] > 0:
        keep_nms = apply_bev_nms(
            boxes=boxes,
            scores=scores,
            labels=labels,
            iou_thresh=float(bev_nms_iou_thresh),
            class_aware=bool(bev_nms_class_aware),
        )
        boxes = boxes[keep_nms]
        scores = scores[keep_nms]
        labels = labels[keep_nms]
    if convert_to_global and boxes.shape[0] > 0:
        pose = np.asarray(ego_pose, dtype=np.float32)
        frame = str(box_frame).strip().lower()
        if frame == "lidar":
            if lidar2ego_pose is None:
                # Fallback for infos that do not expose lidar2ego.
                # In this case treat boxes as already in ego frame.
                frame = "ego"
            else:
                pose = pose @ np.asarray(lidar2ego_pose, dtype=np.float32)
        elif frame != "ego":
            raise ValueError(f"Unsupported POST.BOX_FRAME: {box_frame}")
        boxes = transform_ego_to_global(boxes, pose)
    return {"boxes_3d": boxes, "scores": scores, "labels": labels}


class BevformerRunner:
    def __init__(self, cfg: Dict, device: str, split: str):
        install_legacy_openmmlab_shims()

        from mmengine.dataset import Compose, pseudo_collate
        from mmengine.model import revert_sync_batchnorm
        from mmengine.runner import load_checkpoint
        from mmdet3d.apis import init_model
        try:
            from mmdet3d.core.bbox import get_box_type
        except Exception:
            from mmdet3d.structures import get_box_type
        try:
            from mmdet3d.datasets import build_dataset
            self_build_dataset = build_dataset
        except Exception:
            from mmdet3d.registry import DATASETS

            self_build_dataset = DATASETS.build
        try:
            from mmdet.datasets import replace_ImageToTensor
        except Exception:
            def replace_ImageToTensor(pipeline_cfg):
                return pipeline_cfg
        import torch

        third_party_root, config_path, ckpt_path = resolve_bevformer_paths(cfg)
        if not os.path.isdir(third_party_root):
            raise FileNotFoundError(f"THIRD_PARTY_ROOT not found: {third_party_root}")
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"CONFIG_PATH not found: {config_path}")
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"CKPT_PATH not found: {ckpt_path}")

        if third_party_root not in sys.path:
            sys.path.insert(0, third_party_root)
        config_loader = None
        try:
            from mmcv import Config as MMCVConfig

            config_loader = MMCVConfig
        except Exception:
            config_loader = None
        if config_loader is None:
            from mmengine.config import Config as MMEngineConfig

            config_loader = MMEngineConfig

        cfg_mmcv = config_loader.fromfile(config_path)
        self.import_plugins(cfg_mmcv, third_party_root, config_path)

        self.model = init_model(
            config_path,
            checkpoint=None,
            device=device,
            cfg_options={"model.fcos3d_bbox_head": None},
        )
        map_location = "cpu" if str(device).lower().startswith("cpu") else None
        load_checkpoint(self.model, ckpt_path, map_location=map_location)
        if str(device).lower().startswith("cpu"):
            self.model = revert_sync_batchnorm(self.model)
        self.torch = torch
        self.pseudo_collate = pseudo_collate
        self.build_dataset = self_build_dataset
        self.device = next(self.model.parameters()).device
        self.model_name = self.model.__class__.__name__
        self.is_bevformerv2 = self.model_name.lower().startswith("bevformerv2")
        if self.is_bevformerv2 and not hasattr(self.model, "img_backbone"):
            raise RuntimeError(
                "BEVFormerV2 initialization is incomplete on current OpenMMLab stack "
                "(missing `img_backbone`). This indicates remaining 0.x -> 1.x plugin "
                "incompatibility. Please use PRECOMPUTED_DET_PKL or --allow-mock-fallback "
                "until the V2 plugin migration is fully finished."
            )

        pipeline_cfg = copy.deepcopy(self.model.cfg.data.test.pipeline)
        pipeline_cfg = replace_ImageToTensor(pipeline_cfg)
        self.pipeline = Compose(pipeline_cfg)

        box_type_name = getattr(self.model.cfg.data.test, "box_type_3d", "LiDAR")
        box_type_3d, box_mode_3d = get_box_type(box_type_name)
        self.box_type_3d = box_type_3d
        self.box_mode_3d = box_mode_3d
        self.third_party_root = third_party_root
        self.split = split
        self.dataset = None
        self.idx_by_token: Dict[str, int] = {}
        self.idx_by_scene_frame: Dict[Tuple[str, int], int] = {}
        self.v2_dataset_adapter_ready = False
        if self.is_bevformerv2:
            try:
                self._init_dataset_adapter(cfg)
                self.v2_dataset_adapter_ready = True
            except Exception as e:
                print(
                    "[infer_det] warning: BEVFormerV2 dataset adapter unavailable, "
                    f"fallback to info-driven inference. reason: {type(e).__name__}: {e}"
                )

    def _guess_nuscenes_root(self, cfg: Dict) -> Optional[str]:
        candidates = []
        cfg_root = str(cfg.get("NUSCENES_ROOT", "")).strip()
        if cfg_root:
            candidates.append(cfg_root)
        candidates.extend(
            [
                "/share/Data/nuscenes",
                os.path.join(ROOT, "data", "raw", "nuscenes"),
            ]
        )
        for cand in candidates:
            if cand and os.path.isdir(cand):
                if os.path.isdir(os.path.join(cand, "v1.0-mini")):
                    return cand
        return None

    def _resolve_ann_file(self, cfg: Dict, nuscenes_root: Optional[str]) -> Optional[str]:
        ann_override = str(cfg.get("ANN_FILE_OVERRIDE", "")).strip()
        if ann_override:
            p = ann_override if os.path.isabs(ann_override) else os.path.join(ROOT, ann_override)
            if os.path.exists(p):
                return os.path.abspath(p)
        if nuscenes_root:
            p = os.path.join(nuscenes_root, f"nuscenes_infos_temporal_{self.split}.pkl")
            if os.path.exists(p):
                return p

        ann_cfg = str(getattr(self.model.cfg.data.test, "ann_file", "")).strip()
        if ann_cfg:
            if os.path.isabs(ann_cfg) and os.path.exists(ann_cfg):
                return ann_cfg
            p = os.path.join(self.third_party_root, ann_cfg)
            if os.path.exists(p):
                return p
        return None

    def _init_dataset_adapter(self, cfg: Dict) -> None:
        test_cfg = copy.deepcopy(self.model.cfg.data.test)
        test_cfg.test_mode = True
        # Legacy BEVFormer configs pass `classes` to datasets. In mmdet3d 1.x
        # this should be carried by dataset metainfo instead of ctor kwargs.
        if hasattr(test_cfg, "pop"):
            test_cfg.pop("classes", None)
        # Keep raw `data_list` available for legacy BEVFormerV2 dataset methods
        # that still index `self.data_infos` directly.
        test_cfg.serialize_data = False
        nuscenes_root = self._guess_nuscenes_root(cfg)
        ann_file = self._resolve_ann_file(cfg, nuscenes_root=nuscenes_root)
        if ann_file is None:
            raise FileNotFoundError(
                "Cannot resolve ann_file for BEVFormerV2 dataset adapter. "
                "Set ANN_FILE_OVERRIDE in det config or place nuscenes_infos_temporal_<split>.pkl under nuscenes root."
            )
        if nuscenes_root:
            test_cfg.data_root = nuscenes_root
        test_cfg.ann_file = ann_file
        self.dataset = self.build_dataset(test_cfg)

        for idx, sample in enumerate(self.dataset.data_infos):
            tok = str(sample.get("token", ""))
            if tok:
                self.idx_by_token[tok] = idx
            scene = str(sample.get("scene_token", ""))
            frame = int(sample.get("frame_idx", -1))
            if scene and frame >= 0:
                self.idx_by_scene_frame[(scene, frame)] = idx

    def _infer_one_v2_from_dataset(self, info: Dict, cfg: Dict) -> Dict[str, np.ndarray]:
        idx = None
        token = str(info.get("source_token", "")).strip()
        if token:
            idx = self.idx_by_token.get(token, None)
        if idx is None:
            idx = self.idx_by_scene_frame.get((str(info["scene_id"]), int(info["frame_id"])), None)
        if idx is None:
            raise KeyError(
                f"Cannot locate frame in BEVFormerV2 dataset adapter: scene={info['scene_id']} frame={info['frame_id']} token={token}"
            )

        sample_info = self.dataset.data_infos[idx]
        data = self.dataset.prepare_test_data(idx)
        data = self.pseudo_collate([data])
        if self.is_bevformerv2:
            # Normalize V2 input format to the legacy forward_test signature.
            img_item = data.get("img", [None])[0] if isinstance(data.get("img", None), list) else data.get("img", None)
            img = img_item.data if hasattr(img_item, "data") else img_item
            if img is None:
                raise RuntimeError("Missing `img` after collate in V2 fallback path.")
            if hasattr(img, "dim"):
                if img.dim() == 4:
                    img = img.unsqueeze(0).unsqueeze(0)  # [1, 1, N, C, H, W]
                elif img.dim() == 5:
                    img = img.unsqueeze(0)  # [1, L, N, C, H, W]
            if hasattr(img, "to"):
                img = img.to(self.device)

            meta_item = data.get("img_metas", [None])[0] if isinstance(data.get("img_metas", None), list) else data.get("img_metas", None)
            meta = meta_item.data if hasattr(meta_item, "data") else meta_item
            if meta is None:
                raise RuntimeError("Missing `img_metas` after collate in V2 fallback path.")
            if isinstance(meta, dict):
                if all(isinstance(v, dict) for v in meta.values()):
                    for _, one in meta.items():
                        one.setdefault("box_type_3d", self.box_type_3d)
                        one.setdefault("box_mode_3d", self.box_mode_3d)
                else:
                    meta.setdefault("box_type_3d", self.box_type_3d)
                    meta.setdefault("box_mode_3d", self.box_mode_3d)
            data["img"] = [img]
            data["img_metas"] = [[meta]]

        with self.torch.no_grad():
            if self.is_bevformerv2:
                # Keep legacy kwargs format for V2 to avoid mmdet3d-1.x
                # data preprocessor coercing custom fields.
                result = self.model(return_loss=False, **data)
            else:
                result = self.model.test_step(data)
        post_cfg = cfg.get("POST", {}) or {}
        score_thresh = float(post_cfg.get("SCORE_THRESH", 0.05))
        max_boxes = int(post_cfg.get("MAX_BOXES", 300))
        convert_to_global = bool(post_cfg.get("CONVERT_TO_GLOBAL", True))
        box_frame = str(post_cfg.get("BOX_FRAME", "ego")).strip().lower()
        bev_nms_cfg = post_cfg.get("BEV_NMS", {}) or {}
        bev_nms_enabled = bool(bev_nms_cfg.get("ENABLED", False))
        bev_nms_iou_thresh = float(bev_nms_cfg.get("IOU_THRESH", 0.1))
        bev_nms_class_aware = bool(bev_nms_cfg.get("CLASS_AWARE", True))
        lidar2ego_pose = None
        if box_frame == "lidar":
            lidar2ego_pose = resolve_lidar2ego_pose(sample_info)
            if lidar2ego_pose is None:
                lidar2ego_pose = resolve_lidar2ego_pose(info)
        return parse_bevformer_result(
            result[0],
            ego_pose=np.asarray(info["ego_pose"], dtype=np.float32),
            score_thresh=score_thresh,
            max_boxes=max_boxes,
            convert_to_global=convert_to_global,
            box_frame=box_frame,
            lidar2ego_pose=lidar2ego_pose,
            bev_nms_enabled=bev_nms_enabled,
            bev_nms_iou_thresh=bev_nms_iou_thresh,
            bev_nms_class_aware=bev_nms_class_aware,
        )

    @staticmethod
    def import_plugins(cfg_mmcv, third_party_root: str, config_path: str) -> None:
        if cfg_mmcv.get("custom_imports", None):
            from mmengine.utils import import_modules_from_strings

            import_modules_from_strings(**cfg_mmcv["custom_imports"])
        if not getattr(cfg_mmcv, "plugin", False):
            return
        plugin_dir = getattr(cfg_mmcv, "plugin_dir", "")
        if plugin_dir:
            if os.path.isabs(plugin_dir):
                module_dir = os.path.relpath(plugin_dir, third_party_root)
            else:
                module_dir = plugin_dir
        else:
            module_dir = os.path.dirname(config_path)
            module_dir = os.path.relpath(module_dir, third_party_root)
        module_path = ".".join(Path(module_dir).as_posix().strip("/").split("/"))

        # Minimal import set for inference to avoid training-only legacy modules.
        if module_path == "projects.mmdet3d_plugin":
            required_modules = [
                "projects.mmdet3d_plugin.core.bbox.match_costs.match_cost",
                "projects.mmdet3d_plugin.core.bbox.assigners.hungarian_assigner_3d",
                "projects.mmdet3d_plugin.core.bbox.coders.nms_free_coder",
                "projects.mmdet3d_plugin.datasets.pipelines.transform_3d",
                "projects.mmdet3d_plugin.datasets.pipelines.augmentation",
                "projects.mmdet3d_plugin.datasets.nuscenes_dataset_v2",
                "projects.mmdet3d_plugin.models.backbones.vovnet",
                "projects.mmdet3d_plugin.models.utils.bricks",
                "projects.mmdet3d_plugin.models.utils.grid_mask",
                "projects.mmdet3d_plugin.bevformer.modules.transformerV2",
                "projects.mmdet3d_plugin.bevformer.modules.spatial_cross_attention",
                "projects.mmdet3d_plugin.bevformer.modules.temporal_self_attention",
                "projects.mmdet3d_plugin.bevformer.modules.encoder",
                "projects.mmdet3d_plugin.bevformer.modules.decoder",
                "projects.mmdet3d_plugin.bevformer.modules.group_attention",
                "projects.mmdet3d_plugin.bevformer.dense_heads.bevformer_head",
                "projects.mmdet3d_plugin.bevformer.detectors.bevformerV2",
            ]
            for mod in required_modules:
                importlib.import_module(mod)
            from mmdet3d import registry as mmdet3d_registry_local
            from projects.mmdet3d_plugin.bevformer.modules.custom_base_transformer_layer import MyCustomBaseTransformerLayer
            mmdet3d_registry_local.MODELS.register_module(
                name="DetrTransformerDecoderLayer",
                module=MyCustomBaseTransformerLayer,
                force=True,
            )
            return

        importlib.import_module(module_path)

    def reset_temporal(self) -> None:
        if hasattr(self.model, "prev_frame_info") and isinstance(self.model.prev_frame_info, dict):
            self.model.prev_frame_info["prev_bev"] = None
            self.model.prev_frame_info["scene_token"] = None
            self.model.prev_frame_info["prev_pos"] = 0
            self.model.prev_frame_info["prev_angle"] = 0

    def infer_one(self, info: Dict, cfg: Dict) -> Dict[str, np.ndarray]:
        if self.is_bevformerv2 and self.v2_dataset_adapter_ready:
            return self._infer_one_v2_from_dataset(info, cfg)

        camera_names = camera_names_from_info(info)
        if not camera_names:
            raise KeyError("No camera names found in info.")
        image_paths = build_camera_paths(info, camera_names)
        lidar2img, lidar2cam, cam_intrinsic = resolve_lidar2img(info, camera_names, cfg)
        can_bus = build_can_bus(np.asarray(info["ego_pose"], dtype=np.float32))

        data = dict(
            img_filename=image_paths,
            images={
                cam: {
                    "img_path": image_paths[i],
                    "cam2img": cam_intrinsic[i],
                    "lidar2cam": lidar2cam[i],
                }
                for i, cam in enumerate(camera_names)
            },
            sample_idx=f"{info['scene_id']}_{int(info['frame_id'])}",
            timestamp=float(info["timestamp"]) / 1e6,
            scene_token=str(info["scene_id"]),
            can_bus=can_bus,
            prev_idx=-1,
            next_idx=-1,
            sweeps=[],
            pts_filename="",
            lidar2img=lidar2img,
            lidar2cam=lidar2cam,
            cam_intrinsic=cam_intrinsic,
            box_type_3d=self.box_type_3d,
            box_mode_3d=self.box_mode_3d,
            img_fields=[],
            bbox3d_fields=[],
            pts_mask_fields=[],
            pts_seg_fields=[],
            bbox_fields=[],
            mask_fields=[],
            seg_fields=[],
        )
        data = self.pipeline(data)
        if isinstance(data, list):
            if not data:
                raise RuntimeError("Pipeline returned empty list.")
            data = data[0]
        if "img_metas" in data and hasattr(data["img_metas"], "data"):
            meta = data["img_metas"].data
            if isinstance(meta, dict) and "can_bus" in meta:
                meta["can_bus"] = [float(x) for x in np.asarray(meta["can_bus"]).reshape(-1).tolist()]
        data = self.pseudo_collate([data])
        if self.is_bevformerv2 and not self.v2_dataset_adapter_ready:
            img_item = data.get("img", [None])[0] if isinstance(data.get("img", None), list) else data.get("img", None)
            img = img_item.data if hasattr(img_item, "data") else img_item
            if img is None:
                raise RuntimeError("Missing `img` after collate in V2 fallback path.")
            if hasattr(img, "dim") and img.dim() == 4:
                img = img.unsqueeze(0).unsqueeze(0)  # [1, 1, N, C, H, W]
            if hasattr(img, "to"):
                img = img.to(self.device)

            meta_item = data.get("img_metas", [None])[0] if isinstance(data.get("img_metas", None), list) else data.get("img_metas", None)
            meta = meta_item.data if hasattr(meta_item, "data") else meta_item
            if meta is None:
                raise RuntimeError("Missing `img_metas` after collate in V2 fallback path.")
            data["img"] = [img]
            data["img_metas"] = [[OrderedDict({0: meta})]]

        with self.torch.no_grad():
            if self.is_bevformerv2 and not self.v2_dataset_adapter_ready:
                result = self.model(return_loss=False, **data)
            else:
                result = self.model.test_step(data)
        post_cfg = cfg.get("POST", {}) or {}
        score_thresh = float(post_cfg.get("SCORE_THRESH", 0.05))
        max_boxes = int(post_cfg.get("MAX_BOXES", 300))
        convert_to_global = bool(post_cfg.get("CONVERT_TO_GLOBAL", True))
        box_frame = str(post_cfg.get("BOX_FRAME", "ego")).strip().lower()
        bev_nms_cfg = post_cfg.get("BEV_NMS", {}) or {}
        bev_nms_enabled = bool(bev_nms_cfg.get("ENABLED", False))
        bev_nms_iou_thresh = float(bev_nms_cfg.get("IOU_THRESH", 0.1))
        bev_nms_class_aware = bool(bev_nms_cfg.get("CLASS_AWARE", True))
        lidar2ego_pose = resolve_lidar2ego_pose(info) if box_frame == "lidar" else None
        return parse_bevformer_result(
            result[0],
            ego_pose=np.asarray(info["ego_pose"], dtype=np.float32),
            score_thresh=score_thresh,
            max_boxes=max_boxes,
            convert_to_global=convert_to_global,
            box_frame=box_frame,
            lidar2ego_pose=lidar2ego_pose,
            bev_nms_enabled=bev_nms_enabled,
            bev_nms_iou_thresh=bev_nms_iou_thresh,
            bev_nms_class_aware=bev_nms_class_aware,
        )


def main() -> None:
    args = parse_args()
    if args.mock:
        args.backend = "mock"

    work_root = resolve_work_root(ROOT, args.out_root)
    cfg_path = os.path.join(ROOT, args.cfg) if not os.path.isabs(args.cfg) else args.cfg
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    infos_path = os.path.join(work_root, "data", "infos", f"{args.split}_infos.pkl")
    infos = load_pkl(infos_path)
    infos = stable_sort_infos(infos)
    if args.start_index > 0:
        infos = infos[args.start_index :]

    out_path = os.path.join(work_root, "data", "det", f"det_{args.split}.pkl")
    det_out = []
    processed_keys = set()
    if args.resume and os.path.exists(out_path):
        det_out = load_pkl(out_path)
        if isinstance(det_out, list):
            processed_keys = {(str(x["scene_id"]), int(x["frame_id"])) for x in det_out}
        else:
            det_out = []
            processed_keys = set()
    prev_scene = None
    precomputed_index = None
    bevformer_runner: Optional[BevformerRunner] = None
    backend_error = None
    warned_fallback = False
    if args.backend == "bevformer":
        try:
            precomputed_index = load_precomputed_if_any(cfg, work_root=work_root)
            if precomputed_index is None:
                bevformer_runner = BevformerRunner(cfg, device=args.device, split=args.split)
        except Exception as e:
            backend_error = f"{type(e).__name__}: {e}"

    if args.max_frames > 0:
        infos = infos[: args.max_frames]

    for info in infos:
        key = (str(info["scene_id"]), int(info["frame_id"]))
        if key in processed_keys:
            continue
        scene = info["scene_id"]
        is_new_scene = prev_scene is None or scene != prev_scene or info.get("is_first_frame_of_scene", False)

        if args.backend == "mock":
            pred = mock_detector(info)
        else:
            key = (scene, int(info["frame_id"]))
            if precomputed_index is not None:
                pred = precomputed_index.get(
                    key,
                    {
                        "boxes_3d": np.zeros((0, 9), dtype=np.float32),
                        "scores": np.zeros((0,), dtype=np.float32),
                        "labels": np.zeros((0,), dtype=np.int32),
                    },
                )
            elif bevformer_runner is not None:
                if is_new_scene and cfg.get("SEQUENCE", {}).get("RESET_PREV_BEV_ON_NEW_SCENE", True):
                    bevformer_runner.reset_temporal()
                pred = bevformer_runner.infer_one(info, cfg)
            elif args.allow_mock_fallback:
                if not warned_fallback:
                    print(f"[infer_det] warning: BEVFormer backend unavailable, fallback to mock. reason: {backend_error}")
                    warned_fallback = True
                pred = mock_detector(info)
            else:
                raise RuntimeError(
                    "BEVFormer backend requested but unavailable. "
                    f"reason: {backend_error}. "
                    "Set PRECOMPUTED_DET_PKL in config or use --allow-mock-fallback."
                )

        frame = FrameDet(
            scene_id=scene,
            frame_id=int(info["frame_id"]),
            timestamp=int(info["timestamp"]),
            is_first_frame_of_scene=bool(info.get("is_first_frame_of_scene", False)),
            ego_pose=np.asarray(info["ego_pose"], dtype=np.float32),
            cam_intrinsics={k: np.asarray(v, dtype=np.float32) for k, v in info["cam_intrinsics"].items()},
            cam_extrinsics={k: np.asarray(v, dtype=np.float32) for k, v in info["cam_extrinsics"].items()},
            boxes_3d=pred["boxes_3d"],
            scores=pred["scores"],
            labels=pred["labels"],
            bev_feats_path="",
        )
        det_out.append(frame.to_dict())
        processed_keys.add(key)
        prev_scene = scene
        if args.save_every > 0 and len(det_out) % args.save_every == 0:
            save_pkl(det_out, out_path)

    save_pkl(det_out, out_path)
    num_boxes = int(sum(len(x.get("boxes_3d", [])) for x in det_out))
    meta_path = write_artifact_meta(
        artifact_path=out_path,
        tool="infer_det",
        args_dict=vars(args),
        inputs={"infos_path": infos_path},
        summary={"num_frames": int(len(det_out)), "num_boxes": num_boxes, "backend": str(args.backend)},
        config_path=cfg_path,
    )
    print(f"[infer_det] backend={args.backend} saved {len(det_out)} frame detections to {out_path}")
    print(f"[infer_det] metadata saved to {meta_path}")


if __name__ == "__main__":
    main()
