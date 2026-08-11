"""Prune yolo26n, recalibrate BN, then fine-tune to see how much mAP comes back.

The probe (prune_probe.py) measured damage only: ratio 0.05 costs -13.5% GFLOPs
and drops mAP50 0.2656 -> 0.0939 with no recovery attempted. That number answers
"how much did pruning break" but not "is pruning viable", which is what this
script settles.

Two traps this navigates:

1. `m.train()` cannot be used as-is. DetectionTrainer.get_model() builds a FRESH
   DetectionModel from model.yaml and calls .load(weights) on it -- so the yaml's
   original channel counts come back, the pruned shapes are discarded, and the
   mismatched weights are silently skipped. We override get_model() to hand the
   trainer the already-pruned object.

2. The tracing forward must be reverted before training. make_trace_forward()
   returns raw feature maps from both head branches; the detection loss expects
   the shipped forward's structure, so leaving it patched trains against garbage.

Usage:
    python prune_finetune.py                # ratio 0.05, 15 epochs
    python prune_finetune.py 0.05 15
"""
import crt_fix  # noqa: F401
import copy
import os
import sys
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).parent / ".ultralytics_config"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch_pruning as tp  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from ultralytics.models.yolo.detect import DetectionTrainer  # noqa: E402

import c2f_v2  # noqa: E402
from prune_probe import make_trace_forward, protected_convs, recalibrate_bn  # noqa: E402

WEIGHTS = Path(__file__).parent / "runs/detect/yolo26n_e30/weights/best.pt"

BASE_MAP50 = 0.2656  # rect=False, batch 16 -- see HANDOFF.md
BASE_MAP = 0.1464


class PrunedTrainer(DetectionTrainer):
    """Trainer that fine-tunes an existing model object instead of rebuilding it.

    DetectionTrainer.get_model() normally does
        model = DetectionModel(cfg, nc=...); model.load(weights)
    which reconstructs the architecture from the yaml. After pruning, the yaml no
    longer describes the model, so that would silently undo the pruning. Handing
    back the live object is the whole point of this subclass.
    """

    pruned_model = None  # assigned before m.train(trainer=PrunedTrainer)

    def get_model(self, cfg=None, weights=None, verbose=True):
        return PrunedTrainer.pruned_model


def prune(net, head, ratio, example):
    """Structured channel prune, returning (params_before, params_after, macs_*)."""
    base_macs, base_params = tp.utils.count_ops_and_params(net, example)

    for p in net.parameters():
        p.requires_grad_(True)

    original_forward = head.forward
    head.forward = make_trace_forward(head)
    c2f_v2.convert(net)
    ignored = protected_convs(net, head)

    try:
        imp = tp.importance.GroupMagnitudeImportance(p=2)
        tp.pruner.MetaPruner(
            net,
            example,
            importance=imp,
            pruning_ratio=ratio,
            ignored_layers=ignored,
            global_pruning=False,
            round_to=2,
        ).step()
    finally:
        # MUST happen before training -- see module docstring, trap 2.
        head.forward = original_forward
        for mod in net.modules():
            if isinstance(mod, c2f_v2.C2f_v2):
                mod.c = mod.cv1.conv.out_channels

    macs, params = tp.utils.count_ops_and_params(net, example)
    return base_params, params, base_macs, macs


def val(m, tag):
    r = m.val(
        data="VisDrone.yaml",
        split="val",
        imgsz=640,
        batch=16,
        device=0,
        rect=False,  # same pin as val_visdrone.py, or the mAP is incomparable
        name=tag,
        exist_ok=True,
        plots=False,
    )
    return r.box.map50, r.box.map


def main():
    ratio = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 15

    m = YOLO(WEIGHTS)
    net = m.model.float()
    net.eval()
    head = net.model[-1]
    example = torch.randn(1, 3, 640, 640)

    bp, ap, bm, am = prune(net, head, ratio, example)
    print(f"params {bp:,} -> {ap:,}  ({100*(1-ap/bp):+.1f}%)")
    print(f"MACs   {bm/1e9:.3f}G -> {am/1e9:.3f}G  ({100*(1-am/bm):+.1f}%)")

    net.to(0)
    recalibrate_bn(net, device=0)

    # Measure on a COPY, never on the model we are about to train.
    # Model.val() carries @smart_inference_mode(), and the validator fuses a .pt
    # model in place: fuse_conv_and_bn() swaps in new conv weights and deletes the
    # BN modules. Created under inference mode, those weights are *inference
    # tensors*, and _setup_train's `v.requires_grad = True` then dies with
    # "Setting requires_grad=True on inference tensor outside InferenceMode is not
    # allowed". Copy before validating, and train the pristine object.
    m_eval = YOLO(WEIGHTS)
    m_eval.model = copy.deepcopy(net)
    pre50, pre = val(m_eval, f"ft_pre_r{ratio}")
    print(f"\n[pre-finetune]  mAP50 {pre50:.4f}  mAP50-95 {pre:.4f}")
    del m_eval

    # --- fine-tune -------------------------------------------------------
    # lr0 halved from the 0.01 default: this is recovery from damage, not training
    # from scratch, and the full warmup+LR of a fresh run tends to undo more of the
    # surviving structure than it repairs in a short schedule. Worth sweeping if the
    # result lands close to the decision boundary.
    # Model.train() reads self.model.yaml when building the trainer, so keep the
    # wrapper pointing at the pruned net even though get_model() ignores its args.
    m.model = net
    PrunedTrainer.pruned_model = net
    m.train(
        trainer=PrunedTrainer,
        data="VisDrone.yaml",
        epochs=epochs,
        imgsz=640,
        batch=16,
        workers=4,
        device=0,
        lr0=0.005,
        cos_lr=True,
        name=f"ft_r{ratio}_e{epochs}",
        exist_ok=True,
        plots=True,
    )

    post50, post = val(m, f"ft_post_r{ratio}")

    print("\n=== ratio {:.2f}, {} epochs fine-tune ===".format(ratio, epochs))
    print(f"params        : {bp:,} -> {ap:,}  ({100*(1-ap/bp):+.1f}%)")
    print(f"MACs          : {bm/1e9:.3f}G -> {am/1e9:.3f}G  ({100*(1-am/bm):+.1f}%)")
    print(f"mAP50   base  : {BASE_MAP50:.4f}")
    print(f"        pruned: {pre50:.4f}  ({100*(pre50/BASE_MAP50-1):+.1f}%)")
    print(f"        +ft   : {post50:.4f}  ({100*(post50/BASE_MAP50-1):+.1f}%)")
    print(f"mAP50-95 base : {BASE_MAP:.4f}")
    print(f"        pruned: {pre:.4f}  ({100*(pre/BASE_MAP-1):+.1f}%)")
    print(f"        +ft   : {post:.4f}  ({100*(post/BASE_MAP-1):+.1f}%)")


if __name__ == "__main__":
    main()
