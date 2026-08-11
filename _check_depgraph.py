"""Validate that torch-pruning's DepGraph can parse YOLO26n before we prune anything.

Three questions this answers:
  1. Does DepGraph build at all on a DetectionModel (end2end head, C2PSA, C3k2)?
  2. Are the Concat / residual couplings actually detected? We print one group
     and check it spans more than the single conv we asked about.
  3. Which convs must be protected? The head's final convs emit nc=10 (class)
     and reg_max*4=4 (box) channels -- pruning those breaks decode.

Nothing is modified on disk. This is read-only reconnaissance.
"""

import torch
import torch.nn as nn
import torch_pruning as tp
from ultralytics import YOLO

m = YOLO(r"runs/detect/yolo26n_e30/weights/best.pt")
net = m.model.float()
net.eval()

head = net.model[-1]
nc = head.nc
reg_max = getattr(head, "reg_max", 1)
box_ch = 4 * reg_max
print(f"nc={nc} reg_max={reg_max} box_ch={box_ch}")

# --- 1. find the convs that must never be pruned -------------------------
# Anything emitting exactly nc or box_ch channels inside the head is a final
# predictor conv. Its output channel count is semantic, not a capacity knob.
protected = []
for name, mod in net.named_modules():
    if isinstance(mod, nn.Conv2d) and name.startswith("model.23"):
        if mod.out_channels in (nc, box_ch):
            protected.append((name, mod))

print(f"\nprotected head output convs: {len(protected)}")
for name, c in protected:
    print(f"  {name}  {c.in_channels} -> {c.out_channels}")

# --- 2. build the dependency graph ---------------------------------------
example = torch.randn(1, 3, 640, 640)
DG = tp.DependencyGraph()
try:
    DG.build_dependency(net, example_inputs=example)
    print("\nDepGraph: BUILT OK")
except Exception as e:
    print(f"\nDepGraph: FAILED -> {type(e).__name__}: {e}")
    raise SystemExit(1)

# --- 3. show that coupling is real ---------------------------------------
# Pick a backbone conv that feeds a Concat downstream (layer 6 -> Concat at 12).
probe_name = "model.6.cv2.conv"
probe = dict(net.named_modules())[probe_name]
group = DG.get_pruning_group(probe, tp.prune_conv_out_channels, idxs=[0, 1, 2])

print(f"\n=== pruning group for {probe_name} (asked to drop channels 0,1,2) ===")
n_items = 0
for dep, idxs in group:
    n_items += 1
    target = dep.target._name
    fn = dep.handler.__name__
    print(f"  {fn:<32} {target}  ({len(idxs)} idxs)")
print(f"\ncoupled ops in this single group: {n_items}")
print("^ if this is >1, DepGraph found the Concat/residual coupling correctly.")
