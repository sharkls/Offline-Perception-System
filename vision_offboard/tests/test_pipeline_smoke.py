import os
import shutil
import subprocess
import sys


ROOT = "/share/Code/DetZero/vision_offboard"


def test_pipeline_smoke():
    py = sys.executable
    run_root = os.path.join(ROOT, "data", "mock_runs", "pytest_smoke")
    if os.path.exists(run_root):
        shutil.rmtree(run_root)
    cmds = [
        [py, "tools/preprocess.py", "--split", "train", "--mock", "--out-root", run_root],
        [py, "tools/infer_det.py", "--split", "train", "--backend", "mock", "--out-root", run_root],
        [py, "tools/run_track.py", "--split", "train", "--out-root", run_root],
        [py, "tools/prepare_object_data.py", "--split", "train", "--out-root", run_root],
        [py, "tools/train_refine.py", "--cfg", "configs/refine/grm.yaml", "--split", "train", "--out-root", run_root],
        [py, "tools/train_refine.py", "--cfg", "configs/refine/prm.yaml", "--split", "train", "--out-root", run_root],
        [py, "tools/infer_refine.py", "--cfg", "configs/refine/grm.yaml", "--split", "train", "--out-root", run_root],
        [py, "tools/infer_refine.py", "--cfg", "configs/refine/prm.yaml", "--split", "train", "--out-root", run_root],
        [py, "tools/gen_iou_label.py", "--split", "train", "--out-root", run_root],
        [py, "tools/train_refine.py", "--cfg", "configs/refine/crm.yaml", "--split", "train", "--out-root", run_root],
        [py, "tools/preprocess.py", "--split", "val", "--mock", "--out-root", run_root],
        [py, "tools/infer_det.py", "--split", "val", "--backend", "mock", "--out-root", run_root],
        [py, "tools/run_track.py", "--split", "val", "--out-root", run_root],
        [py, "tools/prepare_object_data.py", "--split", "val", "--out-root", run_root],
        [py, "tools/infer_refine.py", "--cfg", "configs/refine/grm.yaml", "--split", "val", "--out-root", run_root],
        [py, "tools/infer_refine.py", "--cfg", "configs/refine/prm.yaml", "--split", "val", "--out-root", run_root],
        [py, "tools/infer_refine.py", "--cfg", "configs/refine/crm.yaml", "--split", "val", "--out-root", run_root],
        [py, "tools/fuse_output.py", "--split", "val", "--out-root", run_root],
        [py, "tools/eval.py", "--pred", "data/final/final_frame_val.pkl", "--out-root", run_root],
    ]
    for c in cmds:
        subprocess.run(c, cwd=ROOT, check=True)
