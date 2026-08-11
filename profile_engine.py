"""Per-layer timing for a TensorRT engine, joined with each layer's precision.

`inspect_engine.py` answers "how much of the graph is INT8". This answers the question
that actually matters when an INT8 engine is slower than its FP32 baseline: *where does
the time go*. Layer names are the join key between `IProfiler.report_layer_time` and the
engine inspector's precision table, so the output can attribute milliseconds to INT8
compute, FP32 fallback, and format conversion separately.

Needs ProfilingVerbosity.DETAILED for the precision half; without it the timings still
print but every layer lands in the "?" bucket.

Usage:
    python profile_engine.py export/yolo26n_visdrone_int8_f0.08.engine
    python profile_engine.py export/yolo26n_visdrone_fp32.engine 200
"""

import sys
from collections import defaultdict
from pathlib import Path

import crt_fix  # noqa: F401  must precede torch
import trt_env  # noqa: F401  must precede `import tensorrt`

import tensorrt as trt  # noqa: E402
import torch  # noqa: E402

from inspect_engine import precision_of, read_plan  # noqa: E402

WARMUP = 20


class LayerTimer(trt.IProfiler):
    """Accumulates per-layer GPU time across executions.

    TensorRT calls this once per layer per execution, so the totals must be divided by
    the iteration count. Layers that were fused away never report at all.
    """

    def __init__(self):
        trt.IProfiler.__init__(self)
        self.total_ms = defaultdict(float)

    def report_layer_time(self, layer_name, ms):
        self.total_ms[layer_name] += ms


def bucket(prec):
    """Collapse TensorRT's format strings into INT8 / FP32 / other."""
    p = str(prec).upper()
    return "INT8" if "INT8" in p else "FP32" if "FP32" in p or "FLOAT" in p else "其他"


def main(engine_path, iters=100):
    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(read_plan(engine_path))
    if engine is None:
        sys.exit(f"反序列化失败: {engine_path}")

    # Precision per layer, from the same inspector inspect_engine.py uses.
    import json

    info = json.loads(engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))
    layers = info["Layers"] if isinstance(info, dict) else info
    prec = {x["Name"]: precision_of(x) for x in layers if isinstance(x, dict)}

    # Device buffers sized from the engine itself, so this works for any exported model.
    context = engine.create_execution_context()
    torch_dtype = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int8: torch.int8,
                   trt.int32: torch.int32, trt.bool: torch.bool}
    buffers = []
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        shape = tuple(engine.get_tensor_shape(name))
        dtype = torch_dtype[engine.get_tensor_dtype(name)]
        buffers.append(torch.zeros(shape, dtype=dtype, device="cuda"))
        context.set_tensor_address(name, int(buffers[-1].data_ptr()))

    stream = torch.cuda.Stream()
    for _ in range(WARMUP):  # first executions include kernel autotuning and cache warming
        context.execute_async_v3(stream.cuda_stream)
    torch.cuda.synchronize()

    timer = LayerTimer()
    context.profiler = timer
    for _ in range(iters):
        context.execute_async_v3(stream.cuda_stream)
    torch.cuda.synchronize()

    per_iter = {k: v / iters for k, v in timer.total_ms.items()}
    total = sum(per_iter.values())

    print(f"引擎: {Path(engine_path).name}")
    print(f"报告耗时的层: {len(per_iter)}    迭代次数: {iters}")
    print(f"逐层耗时之和: {total:.3f} ms/img\n")

    # The headline: milliseconds attributed to INT8 compute vs FP32 fallback vs conversion.
    by_bucket = defaultdict(lambda: [0.0, 0])
    for name, ms in per_iter.items():
        key = "Reformat" if "reformat" in name.lower() else bucket(prec.get(name, "?"))
        by_bucket[key][0] += ms
        by_bucket[key][1] += 1
    print("--- 耗时归属 ---")
    for key, (ms, n) in sorted(by_bucket.items(), key=lambda kv: -kv[1][0]):
        print(f"  {key:<10} {ms:7.3f} ms  ({ms / total:5.1%})   {n:>3} 层")

    print("\n--- 最慢的 20 层 ---")
    for name, ms in sorted(per_iter.items(), key=lambda kv: -kv[1])[:20]:
        print(f"  {ms:7.4f} ms  [{bucket(prec.get(name, '?')):<4}]  {name[:88]}")


if __name__ == "__main__":
    main(
        sys.argv[1] if len(sys.argv) > 1 else "export/yolo26n_visdrone_int8_f0.08.engine",
        int(sys.argv[2]) if len(sys.argv) > 2 else 100,
    )
