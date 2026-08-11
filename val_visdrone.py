"""Evaluate the YOLO26n VisDrone baseline on the val split.

This doubles as the accuracy harness for the deployment pipeline: the same
call re-run against an exported ONNX / quantized engine produces the mAP
column of the before-after comparison table.

Every run prints the same three blocks (config / accuracy / latency) so any two
are directly comparable — and so it is obvious when they are not.

Usage:                                     # args: <model> <device> <batch>
    python val_visdrone.py                      # .pt baseline, GPU, batch 16
    python val_visdrone.py <model.pt> 0 1       # .pt at batch 1
    python val_visdrone.py <model.onnx> 0       # export on GPU (batch pinned to 1)
    python val_visdrone.py <model.onnx> cpu     # export on CPU
    python val_visdrone.py <model.engine> 0     # TensorRT engine (GPU only)
    python val_visdrone.py predict              # draw boxes on a few images instead
"""
import crt_fix
import trt_env  # noqa: F401  needed before ultralytics imports tensorrt for .engine models
import os
import sys
from pathlib import Path

# Must precede the ultralytics import: without it the global settings.json is
# read and silently reset, clobbering the user's real datasets_dir.
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).parent / ".ultralytics_config"))

# check_requirements() looks for the package literally named "onnxruntime" and tries to
# pip-install it when only "onnxruntime-gpu" is present. Succeeding would put both in the
# env at once — the DLL conflict this setup deliberately avoids. Same switch CI uses.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

from ultralytics import YOLO  # noqa: E402

WEIGHTS = Path(__file__).parent / "runs/detect/yolo26n_e30/weights/best.pt"


def validate(weights=WEIGHTS, device=None, batch=None):
    """Run the full val split and print the metrics we care about."""
    suffix = Path(weights).suffix
    tag = {".pt": "pt", ".onnx": "onnx", ".engine": "trt"}.get(suffix, suffix.lstrip("."))
    if device is None:
        # A TensorRT engine is GPU-only; ONNX defaults to CPU so a plain call measures
        # the portable number rather than silently using CUDA.
        device = "cpu" if suffix == ".onnx" else 0
    if batch is None:
        # Everything we export is static batch 1 (validator.py:194 would force it anyway).
        batch = 16 if suffix == ".pt" else 1
    model = YOLO(weights)
    m = model.val(
        data="VisDrone.yaml",
        split="val",
        imgsz=640,
        batch=batch,
        device=device,
        # validator.py:214 forces rect=False for static-shape exports, so pin it here too.
        # Left at the val() default of True, the .pt run letterboxes to a per-batch rectangle
        # while ONNX pads every image to 640x640 — different preprocessing, incomparable mAP.
        rect=False,
        name=f"val_{tag}_{device}_b{batch}",
        exist_ok=True,
        plots=True,
    )

    print("\n--- 本次配置 ---")
    print(f"模型     : {Path(weights).name}  ({tag})")
    print(f"device   : {device}      batch: {batch}      rect: False")

    print("\n--- 精度 ---")
    print(f"mAP50    : {m.box.map50:.4f}")
    print(f"mAP50-95 : {m.box.map:.4f}")

    # The comparison table needs end-to-end latency: quantization only shrinks the
    # inference term, so quoting it alone overstates the speedup.
    print("\n--- 延迟 (ms/img) ---")
    pre, inf, post = m.speed["preprocess"], m.speed["inference"], m.speed["postprocess"]
    print(f"preprocess  : {pre:6.2f}")
    print(f"inference   : {inf:6.2f}")
    print(f"postprocess : {post:6.2f}")
    print(f"端到端      : {pre + inf + post:6.2f}")

    # Read names once: for non-.pt models this property rebuilds a predictor and
    # reloads the session on every access (model.py:930), spamming the log.
    names = model.names
    print("\n--- 分类别 mAP50-95 ---")
    for c in m.box.ap_class_index:
        print(f"  {names[c]:<18} {m.box.maps[c]:.4f}")


def predict(n=8):
    """Draw predictions on the first n val images so you can eyeball them."""
    val_dir = Path(model_datasets_dir()) / "VisDrone/images/val"
    images = sorted(val_dir.glob("*.jpg"))[:n]
    if not images:
        sys.exit(f"no images under {val_dir}")

    model = YOLO(WEIGHTS)
    model.predict(
        source=[str(p) for p in images],
        imgsz=640,
        conf=0.25,
        device=0,
        save=True,
        name="pred_yolo26n_e30",
        exist_ok=True,
    )


def model_datasets_dir():
    """Resolve datasets_dir from the worktree-local settings."""
    from ultralytics.utils import SETTINGS

    return SETTINGS["datasets_dir"]


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else None
    if arg == "predict":
        predict()
    else:
        validate(
            arg or WEIGHTS,
            sys.argv[2] if len(sys.argv) > 2 else None,
            int(sys.argv[3]) if len(sys.argv) > 3 else None,
        )
