"""Export the VisDrone baseline to ONNX for the deployment pipeline.

Deliberately exports an *unsimplified* graph: step 1 is proving PyTorch and
onnxruntime agree numerically, and a graph-rewriting pass in between would
make any mismatch ambiguous. Simplification is added back as a second,
separately-verified step.

Usage:
    python export_onnx.py            # opset 17 (torch 2.3 default)
    python export_onnx.py 12         # opset 12 (what NCNN/RKNN actually want)
"""

import os
import shutil
import sys
from pathlib import Path

import crt_fix  # noqa: F401  must precede torch/ultralytics/onnx, see its docstring

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).parent / ".ultralytics_config"))

from ultralytics import YOLO  # noqa: E402

ROOT = Path(__file__).parent
WEIGHTS = ROOT / "runs/detect/yolo26n_e30/weights/best.pt"
OUT_DIR = ROOT / "export"


def main(opset=None):
    OUT_DIR.mkdir(exist_ok=True)
    model = YOLO(WEIGHTS)

    path = model.export(
        format="onnx",
        imgsz=640,      # match the val resolution so mAP stays comparable
        batch=1,        # edge inference is batch=1; batch>1 would flatter the latency
        dynamic=False,  # static shapes: TensorRT INT8 calibration and NPU compilers want fixed dims
        simplify=False, # deferred on purpose, see module docstring
        half=False,     # 1080 Ti is Pascal: fp16 runs at 1/64 rate, INT8 is the only real win here
        opset=opset,    # None -> ultralytics picks 17 for torch 2.3
        device=0,
    )

    tag = f"opset{opset}" if opset else "opset_default"
    dst = OUT_DIR / f"yolo26n_visdrone_{tag}.onnx"
    shutil.move(str(path), dst)
    print(f"\n导出完成: {dst}  ({dst.stat().st_size / 1e6:.2f} MB)")
    return dst


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
