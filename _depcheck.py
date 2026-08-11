import importlib.metadata as md
import sys

print("python", sys.version)
for pkg in ["protobuf", "numpy", "sympy", "packaging", "torch", "ultralytics", "onnx", "onnxslim"]:
    try:
        print(f"OK   {pkg:14} {md.version(pkg)}")
    except md.PackageNotFoundError:
        print(f"MISS {pkg:14} -")
