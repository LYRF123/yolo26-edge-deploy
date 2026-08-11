"""Why is model.6.cv2.conv missing from the DepGraph?

Hypotheses:
  A. Tracing ran in eval mode and the end2end Detect head short-circuits some
     branches, so part of the graph never executed.
  B. The module objects in named_modules() are not the ones actually called
     (re-parameterization / fusion swapping them out).
  C. It IS in the graph but under a different key.

We list what the graph actually contains and diff it against named_modules().
"""

import torch
import torch.nn as nn
import torch_pruning as tp
from ultralytics import YOLO

m = YOLO(r"runs/detect/yolo26n_e30/weights/best.pt")
net = m.model.float()
net.eval()

named = {id(mod): name for name, mod in net.named_modules()}

example = torch.randn(1, 3, 640, 640)
DG = tp.DependencyGraph()
DG.build_dependency(net, example_inputs=example)

in_graph = []
for mod in DG.module2node.keys():
    if isinstance(mod, nn.Conv2d):
        in_graph.append(named.get(id(mod), f"<unnamed {mod}>"))

all_convs = [n for n, mod in net.named_modules() if isinstance(mod, nn.Conv2d)]

print(f"conv2d in model      : {len(all_convs)}")
print(f"conv2d in depgraph   : {len(in_graph)}")

missing = [n for n in all_convs if n not in set(in_graph)]
print(f"\nMISSING from graph ({len(missing)}):")
for n in missing:
    print("  ", n)

print(f"\nPRESENT sample (first 12):")
for n in sorted(x for x in in_graph if not x.startswith("<"))[:12]:
    print("  ", n)

# Is the model in end2end mode? That changes which head branches execute.
head = net.model[-1]
print("\nhead.end2end:", getattr(head, "end2end", None))
print("net.training:", net.training)
