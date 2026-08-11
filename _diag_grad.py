"""Decisive test: is there an autograd graph at all?

torch-pruning's DepGraph discovers dependencies by walking grad_fn backwards from
the outputs. If requires_grad is False everywhere, the forward produces no grad_fn
and the graph is empty no matter what the head does -- which would explain 1/126
regardless of the forward patch.

Checks, in order of how cheap they are to fix:
  1. do params require grad?
  2. did my forward patch actually take effect?
  3. does the output carry a grad_fn?
"""
import crt_fix  # noqa: F401
import os
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).parent / ".ultralytics_config"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402

m = YOLO(Path(__file__).parent / "runs/detect/yolo26n_e30/weights/best.pt")
net = m.model.float()
net.eval()
head = net.model[-1]

n_req = sum(1 for p in net.parameters() if p.requires_grad)
n_tot = sum(1 for _ in net.parameters())
print(f"1. params requiring grad: {n_req}/{n_tot}")

print(f"2. head.forward is       : {head.forward}")
print(f"   Detect.forward is     : {type(head).forward}")

example = torch.randn(1, 3, 640, 640)
y = net(example)
out = y[0] if isinstance(y, (list, tuple)) else y
print(f"3. output type {type(y).__name__}, tensor shape {tuple(out.shape)}")
print(f"   grad_fn: {out.grad_fn}")

# Now force grad on and retest
for p in net.parameters():
    p.requires_grad_(True)
y2 = net(example)
out2 = y2[0] if isinstance(y2, (list, tuple)) else y2
print(f"\nafter requires_grad_(True):")
print(f"   grad_fn: {out2.grad_fn}")
