"""Verify the C2f -> C2f_v2 rewrite is a no-op numerically, before trusting it.

Compares BEFORE the head's TopK, not after. The (1,300,6) end2end output is
TopK-selected, so a sub-ULP difference can swap two rows and make an element-wise
diff report a huge error on a graph that is actually identical -- the same trap
check_onnx_parity.py documents. Raw feature maps have a fixed layout, so a plain
element-wise comparison is meaningful there.

Runs on CPU: cuDNN may pick a different algorithm for a 2c-output conv than for a
c-output one, which would add accumulation noise unrelated to whether the rewrite
is correct.
"""
import crt_fix  # noqa: F401
import os
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).parent / ".ultralytics_config"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402

import c2f_v2  # noqa: E402
from prune_probe import make_trace_forward  # noqa: E402

torch.manual_seed(0)

m = YOLO(Path(__file__).parent / "runs/detect/yolo26n_e30/weights/best.pt")
net = m.model.float().cpu()
net.eval()
head = net.model[-1]

# Raw feature maps, no TopK -- see module docstring.
head.forward = make_trace_forward(head)

example = torch.randn(1, 3, 640, 640)

with torch.no_grad():
    before = net(example)
params_before = sum(p.numel() for p in net.parameters())

n = c2f_v2.convert(net)
net.eval()

with torch.no_grad():
    after = net(example)
params_after = sum(p.numel() for p in net.parameters())

print(f"converted C2f/C3k2 modules : {n}")
print(f"params before / after      : {params_before:,} / {params_after:,}")
print(f"params unchanged           : {params_before == params_after}")
print(f"n output tensors           : {len(before)} / {len(after)}")

worst = 0.0
for i, (b, a) in enumerate(zip(before, after)):
    if b.shape != a.shape:
        print(f"  !! tensor {i} shape changed {tuple(b.shape)} -> {tuple(a.shape)}")
        continue
    d = (b - a).abs().max().item()
    worst = max(worst, d)
    print(f"  tensor {i} {tuple(b.shape)}  max|diff| = {d:.3e}")

print(f"\nworst max|diff| = {worst:.3e}")
print("VERDICT:", "equivalent" if worst < 1e-5 and params_before == params_after else "NOT equivalent")
