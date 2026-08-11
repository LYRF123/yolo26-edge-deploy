"""看看 best.pt 里到底装了什么。分两层看：先当压缩包看，再当 torch 对象看。"""
import zipfile, torch, pathlib

CKPT = r"runs\detect\yolo26n_e30\weights\best.pt"

# ---- 第 1 层：torch.save 存出来的其实是个 ZIP 压缩包 ----
print("=" * 55)
print("【1】当成 ZIP 打开，看内部结构")
print("=" * 55)
with zipfile.ZipFile(CKPT) as z:
    names = z.namelist()
    print(f"内部条目数: {len(names)}")
    for n in names[:6]:
        print(f"  {n:<45} {z.getinfo(n).file_size:>10,} B")
    print(f"  ... 其余 {max(0, len(names) - 6)} 项多为权重张量的裸字节")

# ---- 第 2 层：真正 load 进来，看顶层字典有哪些 key ----
print()
print("=" * 55)
print("【2】torch.load 之后，顶层是什么")
print("=" * 55)
ckpt = torch.load(CKPT, map_location="cpu")
print(f"顶层类型: {type(ckpt)}")
for k, v in ckpt.items():
    desc = type(v).__name__
    if hasattr(v, "shape"):
        desc = f"Tensor{tuple(v.shape)}"
    elif isinstance(v, (str, int, float)):
        desc = f"{desc} = {v!r}"[:60]
    elif isinstance(v, dict):
        desc = f"dict({len(v)} keys)"
    print(f"  {k:<16} -> {desc}")

# ---- 关键区别：里面存的是"整个模型对象"还是"一堆张量" ----
print()
print("=" * 55)
print("【3】model 这一项是对象还是张量字典？")
print("=" * 55)
m = ckpt.get("model")
print(f"  type(ckpt['model']) = {type(m)}")
print(f"  是 nn.Module 吗: {isinstance(m, torch.nn.Module)}")
if isinstance(m, torch.nn.Module):
    sd = m.state_dict()
    print(f"  它的 state_dict 有 {len(sd)} 个张量（这才是你熟悉的 .pth 里存的东西）")
    for i, (k, v) in enumerate(list(sd.items())[:3]):
        print(f"    {k:<40} {tuple(v.shape)}")
    print(f"    ...")
    print(f"  参数总量: {sum(p.numel() for p in m.parameters()):,}")
    print(f"  yaml 结构信息也在对象里: {'yaml' in dir(m)}")
print()
print(f"文件体积: {pathlib.Path(CKPT).stat().st_size / 1e6:.2f} MB")
