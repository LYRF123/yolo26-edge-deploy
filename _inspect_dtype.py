"""checkpoint 里的权重到底是什么精度？"""
import torch, collections

ckpt = torch.load(r"runs\detect\yolo26n_e30\weights\best.pt", map_location="cpu")
m = ckpt["model"]

cnt = collections.Counter(v.dtype for v in m.state_dict().values())
print("state_dict 中各 dtype 的张量数量：")
for dt, n in cnt.items():
    print(f"  {dt}: {n}")

n_param = sum(p.numel() for p in m.parameters())
print()
print(f"参数量           : {n_param:,}")
print(f"若 fp32 存储     : {n_param * 4 / 1e6:.2f} MB")
print(f"若 fp16 存储     : {n_param * 2 / 1e6:.2f} MB")
print(f"实际文件         : 5.41 MB")
