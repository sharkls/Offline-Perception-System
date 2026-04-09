# Vision Offboard (Pure Vision Offline Perception)

This directory contains a step-by-step implementation scaffold for the offline pure-vision BEV pipeline:

`DET -> TRK -> GRM -> PRM -> CRM -> FUSE`

Current status focuses on Priority-1:
- schema + preprocess + det -> track -> eval smoke chain
- BEVFormer third-party code vendored under `third_party/BEVFormer`
- refine MVP chain is now runnable end-to-end:
  `prepare_object_data -> GRM -> PRM -> IoU label -> CRM -> fuse -> eval`

## Layout
- `third_party/BEVFormer`: upstream BEVFormer code (git clone)
- `vision_offboard/common/schema.py`: unified data schemas
- `tools/preprocess.py`: generate/sync frame info pkl
- `tools/infer_det.py`: detection export script (with BEVFormer-sequence contract)
- `tools/run_track.py`: offline tracker baseline
- `tools/prepare_object_data.py`: export track-centric refine input with path-based fp16 features
- `tools/train_refine.py`: stage-wise GRM/PRM/CRM MVP trainer
- `tools/infer_refine.py`: stage-wise refine inference
- `tools/gen_iou_label.py`: CRM IoU label generator
- `tools/fuse_output.py`: merge GRM/PRM/CRM outputs into final frame-level predictions
- `tools/eval.py`: simple metric summary

## Quick smoke test
```bash
cd /share/Code/DetZero/vision_offboard
python tools/preprocess.py --split train --mock
python tools/infer_det.py --split train --backend mock
python tools/run_track.py --split train
python tools/prepare_object_data.py --split train
python tools/train_refine.py --cfg configs/refine/grm.yaml --split train
python tools/train_refine.py --cfg configs/refine/prm.yaml --split train
python tools/infer_refine.py --cfg configs/refine/grm.yaml --split train
python tools/infer_refine.py --cfg configs/refine/prm.yaml --split train
python tools/gen_iou_label.py --split train
python tools/train_refine.py --cfg configs/refine/crm.yaml --split train
python tools/preprocess.py --split val --mock
python tools/infer_det.py --split val --backend mock
python tools/run_track.py --split val
python tools/prepare_object_data.py --split val
python tools/infer_refine.py --cfg configs/refine/grm.yaml --split val
python tools/infer_refine.py --cfg configs/refine/prm.yaml --split val
python tools/infer_refine.py --cfg configs/refine/crm.yaml --split val
python tools/fuse_output.py --split val
python tools/eval.py --pred data/final/final_frame_val.pkl
```

## BEVFormer integration notes
- Inference must run in strict `scene_id -> frame_id` order.
- Reset temporal state (`prev_bev`) when entering a new scene.
- Keep box format unified as `[x,y,z,w,l,h,yaw,vx,vy]` in global frame.
- `tools/infer_det.py` supports `--backend {mock,bevformer}`.
- For `bevformer` backend in MVP:
  - online frame inference is supported when `CONFIG_PATH + CKPT_PATH` are set and infos provide image paths/calibration.
  - BEVFormerV2 checkpoints are supported via dataset adapter path (recommended for `epoch_24.pth` style weights).
  - alternatively set `PRECOMPUTED_DET_PKL` in `configs/det/bevformer_base.yaml`.
  - use `--allow-mock-fallback` for smoke validation if runtime assets are missing.
  - calibration convention can be configured by `EXTRINSIC_MODE` (`ego_to_cam|cam_to_ego|global_to_cam|cam_to_global`).

## Next priorities
1. Add integration test with real images + checkpoint for online BEVFormer adapter.
2. Replace refine MVP mean-delta baselines with learnable model heads.
3. Extend evaluation from proxy metrics to official nuScenes export/eval.
