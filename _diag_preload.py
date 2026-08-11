"""Test the fix: preload System32's newer CRT so onnx binds to it instead of conda's."""
import ctypes

for dll in (r"C:\Windows\System32\vcruntime140.dll",
            r"C:\Windows\System32\vcruntime140_1.dll",
            r"C:\Windows\System32\msvcp140.dll"):
    ctypes.WinDLL(dll)
    print("preloaded", dll)

import onnx
print("\nonnx import 成功:", onnx.__version__)
print("IR version :", onnx.IR_VERSION)
print("最高 opset :", onnx.defs.onnx_opset_version())
