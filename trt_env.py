"""Make TensorRT's DLLs findable without touching the system PATH.

nvinfer.dll needs cudart64_110.dll, cublas64_11.dll and cudnn64_8.dll at load time,
and they live in three different places here: the TensorRT ZIP, the CUDA redist
archives, and torch's own lib folder. The usual advice is to copy everything into the
CUDA Toolkit folder and edit PATH — machine-wide, easy to get wrong, hard to undo.

`os.add_dll_directory` does the same job scoped to this process. Since Python 3.8,
extension modules load with LOAD_LIBRARY_SEARCH_USER_DIRS, so directories added here
are searched for tensorrt.pyd *and* for the dependencies nvinfer.dll pulls in behind it.

That alone is not enough: `tensorrt/__init__.py:81` has its own `find_lib()` that
walks the `os.environ["PATH"]` *string* and raises `FileNotFoundError: Could not find
nvinfer.dll` before Windows' loader is ever consulted. So prepend to PATH as well —
still process-scoped, since os.environ changes die with the interpreter.

Import this before `import tensorrt`.
"""
import os
import sys
from pathlib import Path

TOOLCHAIN = Path(__file__).parent / "toolchain"


def dll_dirs():
    """The three directories holding TensorRT's runtime dependencies."""
    dirs = []
    for pattern in ("TensorRT-8.6*/lib", "cuda_cudart-*/bin", "libcublas-*/bin"):
        dirs.extend(TOOLCHAIN.glob(pattern))
    # torch ships cuDNN 8.7; TensorRT 8.6 wants 8.9 but loads against 8.7 fine, which
    # saves a 704 MB download. Swap in a real cuDNN here if a layer ever complains.
    dirs.append(Path(sys.prefix) / "Lib/site-packages/torch/lib")
    return [d for d in dirs if d.is_dir()]


def apply():
    """Register the directories both ways. Returns what was added, for diagnostics."""
    added = dll_dirs()
    for d in added:
        os.add_dll_directory(str(d))  # for tensorrt.pyd and nvinfer.dll's own dependencies
    # for tensorrt/__init__.py's hand-rolled find_lib(), which only reads this string
    os.environ["PATH"] = os.pathsep.join([str(d) for d in added] + [os.environ.get("PATH", "")])
    return added


apply()
