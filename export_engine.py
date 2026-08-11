"""Build TensorRT engines (FP32 / INT8) from the VisDrone baseline.

Produces the rows of the quantization comparison table. Run `val_visdrone.py`
against each .engine afterwards to fill in the mAP and latency columns.

Three choices here that differ from the ultralytics defaults, all deliberate:

`split="train"` — `exporter.py:933` reads calibration images from `self.args.split`,
which defaults to `val`. That calibrates INT8 on the very images the mAP is then
measured on: the quantization scales get tuned to the test set, and the reported
accuracy drop comes out smaller than a real deployment would see. Calibrate on
train, evaluate on val.

`simplify=False` — matches the ONNX artifact already verified at 6.10e-05 parity, so
any accuracy change here is attributable to quantization and nothing else. (It also
sidesteps onnxslim, which wants sympy>=1.13.1 while this env pins 1.12 for torch.)

`batch=1` — the engine's input shape is static, and TensorRT's calibrator feeds
batches shaped like that input, so calibration runs one image at a time too. Edge
inference is batch 1 regardless; a larger batch would only flatter the latency.

`TRT_CALIB_ALGO` — `engine.py:347` hardcodes MINMAX_CALIBRATION unless a DLA is present.
MinMax takes each tensor's raw min/max, so one outlier activation stretches the range and
strands most of the 256 levels on empty space; entropy calibration picks a clipping
threshold instead. That file now reads this env var so both can be measured; this script
sets it, and keeps a *separate calibration cache per algorithm* -- see `use_cache_for()`
for why that is not optional.

`TRT_FP32_LAYERS` — extra layers to keep out of INT8, chosen via the `keep` argument and
the `FP32_PRESETS` table below. `ends` is the textbook exemption of the first and last
layers; `none` reproduces the plain quantization.

Usage:
    python export_engine.py fp32                       # baseline engine, no quantization
    python export_engine.py fp16                       # half precision (see the Pascal note below)
    python export_engine.py int8                       # INT8 PTQ, MinMax, ~500 calibration images
    python export_engine.py int8 entropy               # entropy calibration (measured worse, see 4.6)
    python export_engine.py int8 minmax ends           # keep stem + head output convs in FP32
    python export_engine.py int8 minmax ends 0.3       # ... with a bigger calibration set

On FP16 here: `builder.platform_has_fast_fp16` reports True on this GPU, but that flag
only means the architecture recognises FP16 instructions. GP102 (sm_61) runs FP16 at
1/64 of its FP32 rate, so the resulting engine is expected to be *slower* than FP32
while also being less accurate. Measured anyway — "we tried it and here is the number"
is worth more than citing the spec sheet.
"""

import os
import shutil
import sys
from pathlib import Path

import crt_fix  # noqa: F401  must precede torch/ultralytics/onnx, see its docstring
import trt_env  # noqa: F401  must precede `import tensorrt`, see its docstring

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).parent / ".ultralytics_config"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

from ultralytics import YOLO  # noqa: E402

ROOT = Path(__file__).parent
WEIGHTS = ROOT / "runs/detect/yolo26n_e30/weights/best.pt"
OUT_DIR = ROOT / "export"

# VisDrone train is 6471 images; TensorRT recommends ~500 for calibration and
# ultralytics warns below 300. 0.08 lands at ~517.
CALIB_FRACTION = 0.08


# exporter.py maps this straight onto the TensorRT builder flags; None leaves the
# network in FP32. Anything not listed is a typo, and silently building FP32 under a
# wrong filename would poison the comparison table.
QUANTIZE = {"fp32": None, "fp16": 16, "int8": 8}

CALIB_ALGOS = ("minmax", "entropy")

# Name substrings for layers to keep in FP32, on top of the confidence Sigmoid that
# `utils/export/engine.py` always pins. Names verified against the ONNX graph rather than
# guessed -- guessing the Sigmoid names is exactly what caused the bug in DEPLOY_RESULTS 5.7.
# The head's output convs are bare `nn.Conv2d` (no `/conv/` segment, unlike ultralytics'
# `Conv` module), which is what makes `one2one_cvN.M.2/conv` unambiguous.
FP32_PRESETS = {
    "none": [],
    "ends": [
        "/model.0/conv/conv",  # stem: consumes raw pixels
        *[f"one2one_cv{b}.{p}.2/conv" for b in (2, 3) for p in (0, 1, 2)],  # box + cls outputs, P3/P4/P5
    ],
}

# engine.py:382 derives the calibration cache path from the ONNX filename alone, so it is
# shared across algorithms. A stale cache is read without complaint and the build log still
# prints the algorithm it *asked* for -- the scales would silently be the previous run's.
CACHE = WEIGHTS.with_suffix(".cache")


def use_cache_for(algo):
    """Install the cached scales belonging to `algo`, and return where to save them after.

    Never leaves another algorithm's cache in place: a missing cache costs 220 s of
    recalibration, a wrong one costs a wrong row in the comparison table.
    """
    stash = CACHE.with_name(f"{CACHE.stem}.{algo}.cache")
    CACHE.unlink(missing_ok=True)
    if stash.exists():
        shutil.copy(stash, CACHE)
        print(f"复用 {algo} 校准缓存: {stash.name}")
    else:
        print(f"没有 {algo} 校准缓存,将重新校准(约 220 s)")
    return stash


def main(precision="int8", calib="minmax", keep="none", fraction=CALIB_FRACTION):
    if precision not in QUANTIZE:
        sys.exit(f"precision 必须是 {'/'.join(QUANTIZE)},收到 {precision!r}")
    if calib not in CALIB_ALGOS:
        sys.exit(f"calib 必须是 {'/'.join(CALIB_ALGOS)},收到 {calib!r}")
    if keep not in FP32_PRESETS:
        sys.exit(f"keep 必须是 {'/'.join(FP32_PRESETS)},收到 {keep!r}")
    OUT_DIR.mkdir(exist_ok=True)
    int8 = precision == "int8"
    stash = use_cache_for(calib) if int8 else None
    os.environ["TRT_CALIB_ALGO"] = calib  # both read by utils/export/engine.py
    os.environ["TRT_FP32_LAYERS"] = ",".join(FP32_PRESETS[keep])
    model = YOLO(WEIGHTS)

    path = model.export(
        format="engine",
        imgsz=640,
        batch=1,
        dynamic=False,
        simplify=False,
        opset=None,
        device=0,
        quantize=QUANTIZE[precision],
        data="VisDrone.yaml",
        split="train",       # calibrate on train, never on the split we score
        fraction=fraction if int8 else 1.0,
        workspace=4,         # GiB of scratch TensorRT may use while picking kernels
        verbose=False,
    )

    tag = f"int8_{calib}_{keep}_f{fraction}" if int8 else precision
    dst = OUT_DIR / f"yolo26n_visdrone_{tag}.engine"
    shutil.move(str(path), dst)
    if int8 and CACHE.exists():
        shutil.copy(CACHE, stash)  # keep this algorithm's scales for the next rebuild
    print(f"\n导出完成: {dst}  ({dst.stat().st_size / 1e6:.2f} MB)")
    print(f"下一步: python val_visdrone.py {dst} 0 1")
    return dst


if __name__ == "__main__":
    main(
        sys.argv[1] if len(sys.argv) > 1 else "int8",
        sys.argv[2] if len(sys.argv) > 2 else "minmax",
        sys.argv[3] if len(sys.argv) > 3 else "none",
        float(sys.argv[4]) if len(sys.argv) > 4 else CALIB_FRACTION,
    )
