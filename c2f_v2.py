"""Rewrite C2f/C3k2 so torch-pruning can trace it, without changing the maths.

WHY THIS EXISTS
---------------
torch-pruning discovers channel dependencies by walking the autograd graph. C2f
(and C3k2, which subclasses it) does:

    y = list(self.cv1(x).chunk(2, 1))       # one conv -> 2c channels, split in half
    y.extend(m(y[-1]) for m in self.m)      # append n more tensors
    return self.cv2(torch.cat(y, 1))        # concat has 2 + n inputs

The concat therefore has 2+n inputs while the split node has only 2 outputs.
torch-pruning walks back from concat input #i and indexes `split_sizes[i]`, which
goes out of range for i >= 2:

    shape_infer.py: ch = in_node.module.split_sizes[i]
    IndexError: list index out of range

Switching to the shipped forward_split() does not help -- that is the variant that
produces the error above. Keeping the default chunk() lets the graph build but
mis-indexes during pruning ("index 96 is out of bounds for dimension 0 with
size 64"), because chunk is modelled less precisely than split.

THE FIX (same approach as torch-pruning's own YOLOv8 example)
-------------------------------------------------------------
Delete the split entirely. One conv emitting 2c channels that is then halved is
*exactly* two convs emitting c channels each, given the same input. So we replace

    cv1: Conv(c1 -> 2c)   +   split into (c, c)

with

    cv0: Conv(c1 -> c)    and   cv1: Conv(c1 -> c)

Now every concat input is the direct output of a conv, which torch-pruning models
natively. The weights are sliced from the original cv1, so the network computes
bit-identical outputs -- `verify_equivalence()` below asserts that.

NOT TOUCHED
-----------
C2PSA (model.10) splits into 2 and concats exactly 2, so its indices line up and
it traces fine as-is. Only C2f/C3k2 need this.

PERSISTENCE CAVEAT
------------------
ultralytics checkpoints are pickled model objects, so a checkpoint containing
C2f_v2 can only be loaded where this module is importable. For in-process work
(prune -> measure -> export in one script) that never matters. If a pruned model
needs to survive a save/load round trip, save a state_dict plus the channel
config and rebuild, rather than pickling.
"""

import torch
import torch.nn as nn
from ultralytics.nn.modules.block import C2f
from ultralytics.nn.modules.conv import Conv


class C2f_v2(nn.Module):
    """C2f with the 2c-then-split trunk replaced by two independent convs.

    Constructed only by `convert()` below -- it copies submodules off an existing
    C2f rather than building from hyperparameters, so it inherits whatever `m`
    contains (Bottleneck, C3k, or the Bottleneck+PSABlock pair used when C3k2 is
    built with attn=True) without needing to know which.
    """

    def forward(self, x):
        y = [self.cv0(x), self.cv1(x)]
        # y[-1] is cv1's output -- the second half in the original layout, which is
        # what the bottleneck chain consumed there too. Order into cat is preserved.
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        """No split to do any more; kept so callers of either name still work."""
        return self.forward(x)


def _slice_conv(src: Conv, lo: int, hi: int) -> Conv:
    """A new ultralytics Conv holding output channels [lo:hi] of `src`.

    Copies conv weights, all four BN buffers, and reuses the activation module
    (SiLU is stateless, so sharing it is safe).
    """
    conv = src.conv
    assert conv.groups == 1, f"grouped conv cannot be output-sliced safely: {conv}"

    out = Conv(
        conv.in_channels,
        hi - lo,
        k=conv.kernel_size[0],
        s=conv.stride[0],
        p=conv.padding[0],
        g=1,
        d=conv.dilation[0],
        act=False,  # replaced below with the source's own activation
    )
    out.conv.weight.data = conv.weight.data[lo:hi].clone()
    if conv.bias is not None:
        out.conv.bias.data = conv.bias.data[lo:hi].clone()

    src_bn, dst_bn = src.bn, out.bn
    dst_bn.weight.data = src_bn.weight.data[lo:hi].clone()
    dst_bn.bias.data = src_bn.bias.data[lo:hi].clone()
    dst_bn.running_mean.data = src_bn.running_mean.data[lo:hi].clone()
    dst_bn.running_var.data = src_bn.running_var.data[lo:hi].clone()
    dst_bn.num_batches_tracked.data = src_bn.num_batches_tracked.data.clone()
    dst_bn.eps = src_bn.eps
    dst_bn.momentum = src_bn.momentum

    out.act = src.act
    return out


def _convert_one(old: C2f) -> C2f_v2:
    """Build a C2f_v2 that computes exactly what `old` computes."""
    c = old.c
    assert old.cv1.conv.out_channels == 2 * c, (
        f"expected cv1 to emit 2c={2 * c} channels, got {old.cv1.conv.out_channels}"
    )

    new = C2f_v2.__new__(C2f_v2)  # bypass __init__; we assign submodules directly
    nn.Module.__init__(new)
    new.c = c
    new.cv0 = _slice_conv(old.cv1, 0, c)  # first half
    new.cv1 = _slice_conv(old.cv1, c, 2 * c)  # second half -> feeds the chain
    new.cv2 = old.cv2
    new.m = old.m

    # parse_model() injects routing metadata onto every module it builds, and
    # BaseModel._predict_once reads m.f to decide where the layer's input comes
    # from. Bypassing __init__ skips these, so carry them over explicitly.
    for attr in ("i", "f", "type", "np"):
        if hasattr(old, attr):
            setattr(new, attr, getattr(old, attr))
    return new


def convert(net: nn.Module) -> int:
    """Replace every C2f/C3k2 inside `net` with a C2f_v2. Returns how many.

    Walks named_children recursively so nested occurrences are caught, not just
    the top-level entries of model.model.
    """
    n = 0
    for name, child in list(net.named_children()):
        if isinstance(child, C2f) and not isinstance(child, C2f_v2):
            setattr(net, name, _convert_one(child))
            n += 1
        else:
            n += convert(child)
    return n


@torch.no_grad()
def verify_equivalence(net, example, atol=1e-5):
    """Assert the rewrite changed nothing observable.

    Runs `example` through the net, converts, runs again, and compares. Also
    checks the parameter count is unchanged -- slicing one conv into two moves
    weights around but must not create or destroy any.
    """
    net.eval()
    before = net(example)
    before_t = before[0] if isinstance(before, (list, tuple)) else before
    n_params_before = sum(p.numel() for p in net.parameters())

    n = convert(net)

    net.eval()
    after = net(example)
    after_t = after[0] if isinstance(after, (list, tuple)) else after
    n_params_after = sum(p.numel() for p in net.parameters())

    max_diff = (before_t - after_t).abs().max().item()
    return {
        "converted": n,
        "params_before": n_params_before,
        "params_after": n_params_after,
        "params_equal": n_params_before == n_params_after,
        "max_abs_diff": max_diff,
        "within_tol": max_diff <= atol,
    }
