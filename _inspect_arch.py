"""Dump YOLO26n module list + per-layer conv shapes.

Purpose: before pruning anything we need to know (a) which modules exist,
(b) where the detect head starts, and (c) which convs carry the parameters.
Pruning the head's output convs would break the DFL decode, so we must be
able to name them precisely.
"""

from ultralytics import YOLO

m = YOLO(r"runs/detect/yolo26n_e30/weights/best.pt")
net = m.model

print("type:", type(net).__name__)
print("nc:", net.yaml.get("nc"), "scale:", net.yaml.get("scale"))
print("n_modules:", len(net.model))
print()

for i, mod in enumerate(net.model):
    print(f"[{i:2d}] {type(mod).__name__:<20} from={getattr(mod, 'f', '')}")

print()
print("=== Detect head detail ===")
head = net.model[-1]
print("head type:", type(head).__name__)
for name, child in head.named_children():
    print(" ", name, type(child).__name__)
print("nc:", getattr(head, "nc", None), "reg_max:", getattr(head, "reg_max", None),
      "no:", getattr(head, "no", None), "stride:", getattr(head, "stride", None))

print()
print("=== param census ===")
total = sum(p.numel() for p in net.parameters())
print("total params:", total)
import torch.nn as nn
convs = [(n, mod) for n, mod in net.named_modules() if isinstance(mod, nn.Conv2d)]
print("n conv2d:", len(convs))
for n, c in convs[:5]:
    print("  ", n, c.in_channels, "->", c.out_channels, "k", c.kernel_size, "g", c.groups)
print("  ...")
for n, c in convs[-8:]:
    print("  ", n, c.in_channels, "->", c.out_channels, "k", c.kernel_size, "g", c.groups)
