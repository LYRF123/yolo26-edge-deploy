"""Diagnose the onnx_cpp2py_export DLL load failure."""
import glob
import os
import sys
import ctypes

print("Python  :", sys.version.split()[0])

import numpy
print("numpy   :", numpy.__version__)

try:
    import google.protobuf
    from google.protobuf.internal import api_implementation
    print("protobuf:", google.protobuf.__version__, "impl =", api_implementation.Type())
except Exception as e:
    print("protobuf import failed:", e)

try:
    import onnxruntime
    print("onnxrt  :", onnxruntime.__version__, "OK (它自带 DLL，能用说明基础运行库没问题)")
except Exception as e:
    print("onnxrt FAILED:", e)

site = os.path.join(os.path.dirname(sys.executable), "Lib", "site-packages")
print("\n--- onnx 包里的扩展模块 ---")
for p in glob.glob(os.path.join(site, "onnx", "*.pyd")):
    print(f"  {os.path.basename(p):<45} {os.path.getsize(p):>12,} B")

print("\n--- 直接用 ctypes 加载那个 .pyd，看真实 Windows 错误码 ---")
for p in glob.glob(os.path.join(site, "onnx", "onnx_cpp2py_export*.pyd")):
    try:
        ctypes.CDLL(p)
        print("  加载成功:", os.path.basename(p))
    except OSError as e:
        print("  失败:", e)
        print("  GetLastError =", ctypes.get_last_error())

print("\n--- 环境里是否有游离的 protobuf DLL（典型冲突源）---")
found = False
for root in [os.path.dirname(sys.executable), os.path.join(os.path.dirname(sys.executable), "Library", "bin")]:
    for pat in ("libprotobuf*.dll", "protobuf*.dll", "abseil*.dll"):
        for p in glob.glob(os.path.join(root, pat)):
            print("  ", p)
            found = True
if not found:
    print("   无")

print("\n--- MSVC 运行库 ---")
for dll in ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll"):
    try:
        ctypes.CDLL(dll)
        print(f"   {dll}: OK")
    except OSError:
        print(f"   {dll}: 缺失  <-- 这就是原因")
