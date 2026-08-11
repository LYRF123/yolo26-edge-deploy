"""Verify the exported ONNX reproduces PyTorch numerically.

Both backends are fed the *same* preprocessed array. Doing the preprocessing
twice (once per framework) is the classic mistake: it turns a graph-parity test
into a test of two letterbox implementations, and hides real export bugs.

Usage:
    python check_onnx_parity.py [export/yolo26n_visdrone_opset_default.onnx] [n_images]
"""

import sys
from copy import deepcopy
from pathlib import Path

import crt_fix  # noqa: F401  must precede torch/ultralytics/onnx

import os

ROOT = Path(__file__).parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics_config"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402

from ultralytics import YOLO  # noqa: E402
from ultralytics.data.augment import LetterBox  # noqa: E402
from ultralytics.nn.modules.head import Detect  # noqa: E402
from ultralytics.utils import SETTINGS  # noqa: E402

WEIGHTS = ROOT / "runs/detect/yolo26n_e30/weights/best.pt"
IMGSZ = 640
TOL = 1e-4


def preprocess(path):
    """Exactly the ultralytics predict path: letterbox -> RGB -> CHW -> /255."""
    im = cv2.imread(str(path))
    im = LetterBox((IMGSZ, IMGSZ), auto=False)(image=im)
    im = im[..., ::-1].transpose(2, 0, 1)  # BGR->RGB, HWC->CHW
    im = np.ascontiguousarray(im, dtype=np.float32) / 255.0
    return im[None]  # add batch axis


def torch_model():
    """Reproduce exporter.py:775-810 so the PyTorch graph matches what was exported."""
    m = deepcopy(YOLO(WEIGHTS).model).cpu()
    for p in m.parameters():
        p.requires_grad = False
    m.eval()
    m.float()
    m = m.fuse()
    for mod in m.modules():
        if isinstance(mod, Detect):
            mod.dynamic = False
            mod.export = True
            mod.format = "onnx"
    return m


def matched_max_diff(a, b):
    """Compare two (300, 6) detection sets ignoring row order.

    A model ending in TopK has no stable row identity: near-tied scores let
    PyTorch and onnxruntime emit the same detections in a different order, which
    an element-wise diff reports as a huge error. Pair each row with its nearest
    counterpart instead, then measure. Returns (max diff, rows that moved).
    """
    cost = np.abs(a[:, None, :] - b[None, :, :]).max(axis=2)  # (300, 300) L-inf
    j = cost.argmin(axis=1)
    if len(set(j.tolist())) != len(j):
        raise AssertionError("配对不是双射，两边的检测集合确实不同")
    return cost[np.arange(len(a)), j].max(), int((j != np.arange(len(a))).sum())


def main(onnx_path, n=5):
    val_dir = Path(SETTINGS["datasets_dir"]) / "VisDrone/images/val"
    images = sorted(val_dir.glob("*.jpg"))[:n]
    if not images:
        sys.exit(f"no images under {val_dir}")

    tm = torch_model()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name

    print(f"模型   : {onnx_path}")
    print(f"输入   : {sess.get_inputs()[0].name} {sess.get_inputs()[0].shape}")
    print(f"输出   : {[(o.name, o.shape) for o in sess.get_outputs()]}")
    print(f"阈值   : max|A-B| < {TOL}\n")

    worst = 0.0
    for p in images:
        x = preprocess(p)
        with torch.no_grad():
            a = tm(torch.from_numpy(x))
        a = (a[0] if isinstance(a, (list, tuple)) else a).numpy()
        b = sess.run(None, {iname: x})[0]

        if a.shape != b.shape:
            sys.exit(f"形状不一致: torch {a.shape} vs onnx {b.shape}")

        naive = np.abs(a - b).max()
        matched, permuted = matched_max_diff(a[0], b[0])
        worst = max(worst, matched)
        flag = "OK " if matched < TOL else "FAIL"
        note = f"  (有 {permuted} 行因 TopK 并列换序)" if permuted else ""
        print(f"  [{flag}] {p.name:<28} 逐元素 {naive:.3e}   配对后 {matched:.3e}{note}")

    print(f"\n配对后全局最大偏差: {worst:.3e}  ->  {'通过' if worst < TOL else '未通过'}")
    return worst


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else ROOT / "export/yolo26n_visdrone_opset_default.onnx"
    main(path, int(sys.argv[2]) if len(sys.argv) > 2 else 5)
