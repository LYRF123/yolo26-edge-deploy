"""Fetch a TensorRT that this GPU can actually run.

Why 8.6 and not the current release: TensorRT 10 and 11 reject compute capability
6.1 outright ("Unsupported SM: 0x601", NVIDIA/TensorRT#3826). The 1080 Ti is sm_61,
so 8.6.1.6 — the last line that still builds for Pascal — is the only option here.
NVIDIA publishes no Windows wheel for 8.6, only the ZIP, so this downloads it.

Why cudart + cublas too: torch's Windows build statically links its CUDA libraries,
so `torch/lib` has cuDNN but no `cudart64_110.dll` / `cublas64_11.dll`, and there is
no CUDA Toolkit on this box. nvinfer.dll needs both. Taking them from NVIDIA's redist
archives costs 424 MB instead of the 3.2 GB toolkit installer.

cuDNN is deliberately *not* downloaded: torch already ships cudnn64_8.dll (8.7) and
TensorRT 8.6 loads fine against it. `trt_env.py` points at torch/lib for that.

Usage:
    python setup_tensorrt.py            # download + extract (resumable, ~1.75 GB)
    python setup_tensorrt.py --verify   # just re-check what is already on disk
"""
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

# ssh sessions do not inherit the box's proxy; without this the NVIDIA hosts time out.
os.environ.setdefault("http_proxy", "http://127.0.0.1:7890")
os.environ.setdefault("https_proxy", "http://127.0.0.1:7890")

TOOLCHAIN = Path(__file__).parent / "toolchain"

ARCHIVES = {
    "tensorrt": "https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/secure/8.6.1/zip/"
                "TensorRT-8.6.1.6.Windows10.x86_64.cuda-11.8.zip",
    "cudart": "https://developer.download.nvidia.com/compute/cuda/redist/cuda_cudart/windows-x86_64/"
              "cuda_cudart-windows-x86_64-11.8.89-archive.zip",
    "cublas": "https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-x86_64/"
              "libcublas-windows-x86_64-11.11.3.6-archive.zip",
}


def download(url, dst):
    """Fetch url to dst, resuming a partial file instead of restarting it.

    1.3 GB over a proxy is long enough that a dropped connection is likely, and
    starting over each time makes the step feel unreliable when it is not.
    """
    have = dst.stat().st_size if dst.exists() else 0
    headers = {"User-Agent": "Mozilla/5.0"}
    if have:
        headers["Range"] = f"bytes={have}-"

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as r:
        if r.status == 200:  # server ignored Range - restart
            have = 0
        total = have + int(r.headers.get("Content-Length", 0))
        if have and r.status == 416:  # already complete
            return
        print(f"  {dst.name}  {have / 1e6:.0f}/{total / 1e6:.0f} MB")
        with open(dst, "ab" if have else "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
                have += len(chunk)
                print(f"\r  {have / 1e6:8.0f} / {total / 1e6:.0f} MB", end="", flush=True)
    print()


def main(verify_only=False):
    TOOLCHAIN.mkdir(exist_ok=True)

    if not verify_only:
        for name, url in ARCHIVES.items():
            zip_path = TOOLCHAIN / f"{name}.zip"
            print(f"\n[{name}]")
            download(url, zip_path)
            with zipfile.ZipFile(zip_path) as z:
                root = TOOLCHAIN / z.namelist()[0].split("/")[0]
                if root.exists():
                    print(f"  已解压过: {root.name}")
                else:
                    print(f"  解压到 {root.name} ...")
                    z.extractall(TOOLCHAIN)

    print("\n=== 检查关键文件 ===")
    trt = next(TOOLCHAIN.glob("TensorRT-8.6*"), None)
    checks = {
        "nvinfer.dll": trt and trt / "lib/nvinfer.dll",
        "nvonnxparser.dll": trt and trt / "lib/nvonnxparser.dll",
        "cp38 wheel": trt and trt / "python/tensorrt-8.6.1-cp38-none-win_amd64.whl",
        "cudart64_110.dll": next(TOOLCHAIN.glob("cuda_cudart-*/bin/cudart64_110.dll"), None),
        "cublas64_11.dll": next(TOOLCHAIN.glob("libcublas-*/bin/cublas64_11.dll"), None),
    }
    ok = True
    for label, path in checks.items():
        good = path is not None and Path(path).exists()
        ok &= good
        print(f"  {label:<22} {'有  ' + str(path) if good else '缺失'}")

    if ok:
        wheel = trt / "python/tensorrt-8.6.1-cp38-none-win_amd64.whl"
        print(f"\n下一步，自己跑这一句装 Python 绑定：\n  python -m pip install \"{wheel}\"")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main("--verify" in sys.argv))
