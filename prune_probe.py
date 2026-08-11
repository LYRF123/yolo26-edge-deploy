"""Structured-pruning PROBE for yolo26n — measure the damage, do not fine-tune.

Question this answers, as cheaply as possible:
    if we physically delete N% of the channels, how much params/GFLOPs do we
    actually save, and how much mAP does it cost *before* any recovery?

If the mAP collapse is wildly out of proportion to the compute saved, the whole
pruning line is answered here and we skip the fine-tuning sweep.

Why structured and not magnitude/unstructured: this GPU is sm_61 (Pascal). It has
no 2:4 sparse tensor cores, so zeroed weights run at exactly dense speed and
TensorRT's SPARSE_WEIGHTS is a no-op. Only physically removing channels changes
the FLOP count -- and that also carries over to NCNN/RKNN later.

Usage:
    python prune_probe.py            # 0.30 ratio
    python prune_probe.py 0.15
"""
import crt_fix  # noqa: F401  must precede torch/onnx imports (VS2019 vs VS2022 CRT clash)
import os
import sys
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).parent / ".ultralytics_config"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch_pruning as tp  # noqa: E402
from ultralytics import YOLO  # noqa: E402

import c2f_v2  # noqa: E402  split-free C2f/C3k2 so torch-pruning can trace them

WEIGHTS = Path(__file__).parent / "runs/detect/yolo26n_e30/weights/best.pt"


def make_trace_forward(head):
    """A Detect.forward that keeps the whole network in one autograd graph.

    The shipped forward_end2end() does `x_detach = [xi.detach() for xi in x]` and
    feeds the one2one branch from that. Detaching is correct for training (it stops
    one2one gradients from perturbing the shared trunk) but it severs the autograd
    chain that torch-pruning walks backwards to discover dependencies -- which is
    why a naive trace found 1 conv out of 126.

    It then runs _inference() + postprocess() (TopK + gather), which breaks the
    chain a second time.

    So for tracing only: run both heads off the *same, undetached* features and
    return raw tensors. Restored immediately after the graph is built.
    """

    def trace_forward(x):
        outs = []
        for i in range(head.nl):
            outs.append(torch.cat((head.cv2[i](x[i]), head.cv3[i](x[i])), 1))
            outs.append(torch.cat((head.one2one_cv2[i](x[i]), head.one2one_cv3[i](x[i])), 1))
        return outs

    return trace_forward


def protected_convs(net, head, extra_prefixes=()):
    """Convs we refuse to prune, for two different reasons.

    1. Head predictors -- the last conv of each cv2/cv3/one2one_cv2/one2one_cv3
       branch emits exactly reg_max*4 box channels or nc class channels. Their
       output width is semantic, not capacity; pruning it breaks decode.
       12 convs here (2 branches x 3 scales x {box, cls}).

    2. Attention (C2PSA at model.10, and the PSA block inside model.22) -- qkv is
       one conv whose output is split into q/k/v, so its channels are tied to the
       head count rather than being freely removable. torch-pruning models that
       with a strided index mapping, and building it blows up (MemoryError in
       index_mapping.py). Excluding attention is also the honest choice: channel
       pruning assumes channels are interchangeable capacity, which is not true
       inside an attention projection.
    """
    nc = head.nc
    box_ch = 4 * getattr(head, "reg_max", 1)
    out = []
    for name, mod in net.named_modules():
        if not isinstance(mod, nn.Conv2d):
            continue
        if name.startswith("model.23") and mod.out_channels in (nc, box_ch):
            out.append(mod)
        elif ".attn." in name:
            out.append(mod)
        elif any(name.startswith(p + ".") or name == p for p in extra_prefixes):
            # Bisection handle: pass module prefixes on the CLI to take whole
            # blocks out of pruning and see which one is corrupting the indices.
            out.append(mod)
    return out


@torch.no_grad()
def recalibrate_bn(net, n_images=800, batch=16, device=0):
    """Re-estimate BatchNorm running stats on the pruned graph. No weight updates.

    WHY THIS IS MANDATORY, not an optimisation:
    removing a conv's output channels also deletes the downstream weights that
    consumed them, so the downstream pre-BN distribution shifts. That BN's
    running_mean/running_var were estimated with those contributions present, so
    it now normalises against the wrong statistics -- and the error compounds
    through ~40 layers. Measured directly, a 5%-per-layer prune reports mAP 0.0000
    with class logits pinned at the bias prior (sigmoid(-9.46) = 7.8e-05), which
    says nothing about how much capacity was actually lost.

    reset_running_stats() + momentum=None gives a cumulative average over the
    calibration set rather than an exponential one, which is the right estimator
    when we get a single clean pass and no ongoing training.

    Train images, not val: calibrating on the split we measure on would leak.
    """
    from ultralytics.utils import SETTINGS
    from ultralytics.data.augment import LetterBox
    import cv2
    import numpy as np

    img_dir = Path(SETTINGS["datasets_dir"]) / "VisDrone/images/train"
    files = sorted(img_dir.glob("*.jpg"))[:n_images]
    if not files:
        print(f"!! no calibration images under {img_dir} -- skipping BN recalibration")
        return 0

    bns = [mod for mod in net.modules() if isinstance(mod, nn.BatchNorm2d)]
    saved_momentum = [b.momentum for b in bns]
    for b in bns:
        b.reset_running_stats()
        b.momentum = None  # cumulative moving average

    lb = LetterBox(new_shape=(640, 640), auto=False)
    net.train()  # so BN updates running stats; no_grad keeps it weight-frozen
    n_done = 0
    try:
        for i in range(0, len(files), batch):
            chunk = files[i : i + batch]
            ims = []
            for f in chunk:
                im = cv2.imread(str(f))
                if im is None:
                    continue
                im = lb(image=im)[:, :, ::-1].transpose(2, 0, 1)  # BGR->RGB, HWC->CHW
                ims.append(np.ascontiguousarray(im))
            if not ims:
                continue
            x = torch.from_numpy(np.stack(ims)).to(device).float() / 255.0
            net(x)
            n_done += len(ims)
    finally:
        net.eval()
        for b, mom in zip(bns, saved_momentum):
            b.momentum = mom

    print(f"BN recalibrated on {n_done} train images ({len(bns)} BN layers)")
    return n_done


def main():
    ratio = float(sys.argv[1]) if len(sys.argv) > 1 else 0.30
    # e.g. `python prune_probe.py 0.02 model.9,model.10` protects SPPF + C2PSA
    exclude = tuple(p for p in (sys.argv[2].split(",") if len(sys.argv) > 2 else []) if p)

    m = YOLO(WEIGHTS)
    net = m.model.float()
    net.eval()
    head = net.model[-1]

    example = torch.randn(1, 3, 640, 640)

    base_macs, base_params = tp.utils.count_ops_and_params(net, example)
    print(f"=== before ===  params {base_params:,}   MACs {base_macs/1e9:.3f} G")

    # --- make the model traceable ----------------------------------------
    # Two separate blockers, found in this order:
    #  (a) ultralytics loads inference weights with requires_grad=False, so the
    #      forward builds no autograd graph at all and DepGraph sees nothing.
    #      This was the actual cause of the 1/126 coverage.
    #  (b) the end2end head detaches the one2one branch and then runs TopK/gather,
    #      which severs the chain a second time -- see make_trace_forward().
    for p in net.parameters():
        p.requires_grad_(True)

    original_forward = head.forward
    head.forward = make_trace_forward(head)

    #  (c) C2f/C3k2's concat takes 2+n inputs while its split emits only 2, so
    #      torch-pruning's shape inference indexes split_sizes out of range. Neither
    #      shipped forward avoids it (chunk mis-indexes during pruning, split fails
    #      at graph-build). c2f_v2 removes the split entirely by turning the single
    #      2c-channel conv into two c-channel convs -- verified bit-exact by
    #      _test_c2f_v2.py (max|diff| 0.0, params unchanged).
    n_conv = c2f_v2.convert(net)
    print(f"C2f/C3k2 rewritten to C2f_v2: {n_conv}")

    # Collect protected convs AFTER the rewrite: convert() builds fresh cv0/cv1
    # objects, so a list gathered beforehand would hold stale references that
    # ignored_layers can never match.
    ignored = protected_convs(net, head, exclude)
    if exclude:
        print(f"extra protected prefixes: {exclude}")
    print(f"protected (not pruned): {len(ignored)} convs")

    try:
        # sanity: does the patched graph reach the whole net?
        DG = tp.DependencyGraph()
        DG.build_dependency(net, example_inputs=example)
        named = {id(mod): n for n, mod in net.named_modules()}
        reached = sum(1 for mod in DG.module2node if isinstance(mod, nn.Conv2d))
        total = sum(1 for _, mod in net.named_modules() if isinstance(mod, nn.Conv2d))
        print(f"depgraph coverage: {reached}/{total} conv2d")
        if reached < total * 0.8:
            print("!! coverage still poor -- pruning would corrupt the graph. Stopping.")
            return

        imp = tp.importance.GroupMagnitudeImportance(p=2)
        pruner = tp.pruner.MetaPruner(
            net,
            example,
            importance=imp,
            pruning_ratio=ratio,
            ignored_layers=ignored,
            global_pruning=False,  # per-layer ratio; global would starve thin layers
            # cv1's output is split into two equal halves, so its channel count must
            # stay even or the halves diverge and cv2's in_channels no longer match.
            round_to=2,
        )
        pruner.step()
    finally:
        # Only the head's forward was monkeypatched; C2f_v2 is a real module swap
        # and stays in place (its forward needs no split, so nothing to restore).
        # Refresh the cached hidden-channel count that pruning just invalidated.
        head.forward = original_forward
        for mod in net.modules():
            if isinstance(mod, c2f_v2.C2f_v2):
                mod.c = mod.cv1.conv.out_channels

    pruned_macs, pruned_params = tp.utils.count_ops_and_params(net, example)
    print(f"=== after  ===  params {pruned_params:,}   MACs {pruned_macs/1e9:.3f} G")
    print(f"params  -{100*(1-pruned_params/base_params):.1f}%")
    print(f"MACs    -{100*(1-pruned_macs/base_macs):.1f}%")

    # --- does it still run, and is the output shape intact? --------------
    net.eval()
    with torch.no_grad():
        y = net(example)
    out = y[0] if isinstance(y, (list, tuple)) else y
    print(f"forward OK, output {tuple(out.shape)}   (expect (1,300,6))")

    # Distinguish "destroyed but structurally sound" from "structurally broken".
    # Layout is [x1,y1,x2,y2,conf,cls]; a sound-but-ruined model still emits finite
    # numbers with plausible box coords, just with confidences too low to survive
    # the val threshold. NaN/inf means the graph itself is wrong.
    conf = out[0, :, 4]
    print(f"  finite      : {torch.isfinite(out).all().item()}")
    print(f"  conf max/min: {conf.max().item():.6f} / {conf.min().item():.6f}")
    print(f"  conf > 0.001: {(conf > 0.001).sum().item()} / {conf.numel()}")
    print(f"  box xyxy rng: {out[0, :, :4].min().item():.1f} .. {out[0, :, :4].max().item():.1f}")

    # --- BN recalibration, then accuracy ---------------------------------
    net.to(0)
    recalibrate_bn(net, device=0)

    with torch.no_grad():
        y = net(torch.randn(1, 3, 640, 640, device=0))
    out = y[0] if isinstance(y, (list, tuple)) else y
    conf = out[0, :, 4]
    print(f"after recalib -> conf max {conf.max().item():.6f}, >0.001: {(conf > 0.001).sum().item()}/300")

    # --- accuracy, same harness config as val_visdrone.py ----------------
    print("\n=== validating pruned model (BN recalibrated, no fine-tuning) ===")
    m.model = net
    res = m.val(
        data="VisDrone.yaml",
        split="val",
        imgsz=640,
        batch=16,
        device=0,
        rect=False,
        name=f"val_pruned_r{ratio}",
        exist_ok=True,
        plots=False,
    )
    print(f"\nratio {ratio}")
    print(f"mAP50    : {res.box.map50:.4f}   (baseline 0.2656)")
    print(f"mAP50-95 : {res.box.map:.4f}   (baseline 0.1464)")


if __name__ == "__main__":
    main()
