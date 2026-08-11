"""Report which layers of a TensorRT engine actually run in INT8.

`quantize=8` only *permits* INT8; TensorRT decides per layer, and any tensor without a
calibration scale forces the layers around it back to FP32. When an INT8 engine comes
out slower than its FP32 baseline, the question is always the same: how much of the
graph really got quantized, and how many format conversions were inserted to stitch
the INT8 islands back to the FP32 ones.

Only readable when the engine was built with ProfilingVerbosity.DETAILED —
`utils/export/engine.py:312` sets that for INT8 builds, but not for FP32/FP16.

Usage:
    python inspect_engine.py export/yolo26n_visdrone_int8_f0.08.engine
"""

import json
import sys
from collections import Counter
from pathlib import Path

import trt_env  # noqa: F401  must precede `import tensorrt`, see its docstring

import tensorrt as trt  # noqa: E402


def read_plan(engine_path):
    """Strip the ultralytics metadata header and return the raw TensorRT plan.

    `utils/export/engine.py:420` prepends a 4-byte little-endian length followed by a
    JSON blob (class names, imgsz, ...) before the serialized engine. Feeding the whole
    file to the runtime fails the plan's magic-tag assertion.
    """
    raw = Path(engine_path).read_bytes()
    n = int.from_bytes(raw[:4], byteorder="little", signed=True)
    if 0 < n < len(raw):
        try:
            meta = json.loads(raw[4 : 4 + n].decode())
            print(f"元数据: {', '.join(f'{k}={v}' for k, v in meta.items() if k != 'names')}\n")
            return raw[4 + n :]
        except (UnicodeDecodeError, json.JSONDecodeError):
            pass
    return raw  # no header, engine written directly


def layer_info(engine_path):
    """Deserialize the engine and return its per-layer JSON."""
    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(read_plan(engine_path))
    if engine is None:
        sys.exit(f"反序列化失败: {engine_path}")
    inspector = engine.create_engine_inspector()
    info = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))
    layers = info["Layers"] if isinstance(info, dict) else info
    if layers and not isinstance(layers[0], dict):
        sys.exit("引擎里只有层名,没有精度信息 —— 构建时没设 ProfilingVerbosity.DETAILED")
    return layers


def precision_of(layer):
    """Best-effort precision for a layer: TensorRT reports it inconsistently by type."""
    for key in ("Precision", "precision"):
        if key in layer:
            return layer[key]
    outputs = layer.get("Outputs") or []
    if outputs and isinstance(outputs[0], dict):
        return outputs[0].get("Format/Datatype", "?")
    return "?"


def main(engine_path):
    layers = layer_info(engine_path)
    print(f"引擎: {Path(engine_path).name}")
    print(f"层数: {len(layers)}\n")

    precisions = Counter(precision_of(x) for x in layers)
    print("--- 各精度的层数 ---")
    total = sum(precisions.values())
    for prec, n in precisions.most_common():
        print(f"  {str(prec):<28} {n:>4}  ({n / total:5.1%})")

    # Reformat layers are the tax on mixed precision: every INT8<->FP32 boundary needs one.
    reformat = [x for x in layers if "reformat" in x.get("Name", "").lower()]
    print(f"\n--- 格式转换层(Reformat)---\n  {len(reformat)} 个,占 {len(reformat) / total:.1%}")

    print("\n--- 非 INT8 的层,按类型统计 ---")
    non_int8 = [x for x in layers if "INT8" not in str(precision_of(x)).upper()]
    for kind, n in Counter(x.get("LayerType", "?") for x in non_int8).most_common(12):
        print(f"  {kind:<28} {n:>4}")

    print(f"\n非 INT8 层共 {len(non_int8)} / {total}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "export/yolo26n_visdrone_int8_f0.08.engine")
