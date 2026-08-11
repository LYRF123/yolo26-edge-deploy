"""Where exactly does image 0 disagree, and what are those rows?"""
from pathlib import Path

import crt_fix  # noqa: F401
import os

ROOT = Path(__file__).parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics_config"))

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402

from ultralytics.utils import SETTINGS  # noqa: E402
from check_onnx_parity import preprocess, torch_model  # noqa: E402

img = sorted((Path(SETTINGS["datasets_dir"]) / "VisDrone/images/val").glob("*.jpg"))[0]
x = preprocess(img)

tm = torch_model()
with torch.no_grad():
    a = tm(torch.from_numpy(x))
a = (a[0] if isinstance(a, (list, tuple)) else a).numpy()[0]
sess = ort.InferenceSession(str(ROOT / "export/yolo26n_visdrone_opset_default.onnx"),
                            providers=["CPUExecutionProvider"])
b = sess.run(None, {sess.get_inputs()[0].name: x})[0][0]

rowdiff = np.abs(a - b).max(axis=1)
bad = np.where(rowdiff > 1e-4)[0]
print(f"300 行里有 {len(bad)} 行不一致: {bad}\n")
print(f"{'行':>4} | {'torch: conf  cls   x1      y1':<40} | {'onnx:  conf  cls   x1      y1':<40}")
print("-" * 92)
for i in bad[:10]:
    ta, tb = a[i], b[i]
    print(f"{i:>4} | {ta[4]:.6f}  {ta[5]:>3.0f}  {ta[0]:7.2f} {ta[1]:7.2f}"
          f"                | {tb[4]:.6f}  {tb[5]:>3.0f}  {tb[0]:7.2f} {tb[1]:7.2f}")

print(f"\n置信度序列在这些位置附近是否有并列？")
lo = max(0, bad.min() - 3)
hi = min(300, bad.max() + 4)
print("torch conf:", np.array2string(a[lo:hi, 4], precision=7, separator=", "))
print("onnx  conf:", np.array2string(b[lo:hi, 4], precision=7, separator=", "))

print(f"\n两边 conf 列整体是否一致: max diff = {np.abs(a[:,4]-b[:,4]).max():.3e}")
print(f"两边高于 0.25 的框数: torch {(a[:,4]>0.25).sum()}, onnx {(b[:,4]>0.25).sum()}")
