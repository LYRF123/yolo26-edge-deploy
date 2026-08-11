"""List the DLLs that onnx_cpp2py_export actually imports, and conda's protobuf version."""
import glob
import os
import re
import subprocess
import sys

site = os.path.join(os.path.dirname(sys.executable), "Lib", "site-packages")
pyd = glob.glob(os.path.join(site, "onnx", "onnx_cpp2py_export*.pyd"))[0]

data = open(pyd, "rb").read()
dlls = sorted({m.decode("ascii").lower() for m in re.findall(rb"[A-Za-z0-9_.\-]+\.[Dd][Ll][Ll]", data)})
print(f"{os.path.basename(pyd)} 中出现的 DLL 名（{len(dlls)} 个）:")
for d in dlls:
    print("  ", d)

print("\nconda 里 protobuf 相关的包:")
out = subprocess.run([sys.executable.replace("python.exe", "Scripts\\conda.exe"), "list", "protobuf"],
                     capture_output=True, text=True)
print(out.stdout or out.stderr)

lib = os.path.join(os.path.dirname(sys.executable), "Library", "bin", "libprotobuf.dll")
if os.path.exists(lib):
    d = open(lib, "rb").read()
    vers = sorted({m.decode() for m in re.findall(rb"3\.\d{1,2}\.\d{1,2}", d)})[:10]
    print("libprotobuf.dll 里出现的版本串:", vers)
