import importlib.metadata as md

for pkg in ["onnx", "onnxruntime", "onnxruntime-gpu", "onnxslim", "onnxsim",
            "tensorrt", "openvino", "ncnn", "pnnx"]:
    try:
        print(f"OK   {pkg:18} {md.version(pkg)}")
    except md.PackageNotFoundError:
        print(f"MISS {pkg:18} -")
