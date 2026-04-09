import os
import subprocess


ROOT = "/share/Code/DetZero/vision_offboard"


def test_pipeline_smoke():
    cmds = [
        ["python", "tools/preprocess.py", "--split", "train", "--mock"],
        ["python", "tools/infer_det.py", "--split", "train", "--backend", "mock"],
        ["python", "tools/run_track.py", "--split", "train"],
        ["python", "tools/prepare_object_data.py", "--split", "train"],
        ["python", "tools/train_refine.py", "--cfg", "configs/refine/grm.yaml", "--split", "train"],
        ["python", "tools/train_refine.py", "--cfg", "configs/refine/prm.yaml", "--split", "train"],
        ["python", "tools/infer_refine.py", "--cfg", "configs/refine/grm.yaml", "--split", "train"],
        ["python", "tools/infer_refine.py", "--cfg", "configs/refine/prm.yaml", "--split", "train"],
        ["python", "tools/gen_iou_label.py", "--split", "train"],
        ["python", "tools/train_refine.py", "--cfg", "configs/refine/crm.yaml", "--split", "train"],
        ["python", "tools/preprocess.py", "--split", "val", "--mock"],
        ["python", "tools/infer_det.py", "--split", "val", "--backend", "mock"],
        ["python", "tools/run_track.py", "--split", "val"],
        ["python", "tools/prepare_object_data.py", "--split", "val"],
        ["python", "tools/infer_refine.py", "--cfg", "configs/refine/grm.yaml", "--split", "val"],
        ["python", "tools/infer_refine.py", "--cfg", "configs/refine/prm.yaml", "--split", "val"],
        ["python", "tools/infer_refine.py", "--cfg", "configs/refine/crm.yaml", "--split", "val"],
        ["python", "tools/fuse_output.py", "--split", "val"],
        ["python", "tools/eval.py", "--pred", "data/final/final_frame_val.pkl"],
    ]
    for c in cmds:
        subprocess.run(c, cwd=ROOT, check=True)
