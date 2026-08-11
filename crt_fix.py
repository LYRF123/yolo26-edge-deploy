"""Load System32's MSVC runtime before anything else pulls in conda's older copy.

The conda env root ships msvcp140/vcruntime140 14.29 (VS2019) and sits ahead of
System32 (14.44) in the DLL search order, so onnx's VS2022-built extension hits
WinError 1114 during static init. Windows keys loaded modules by base name, so
loading the newer ones by absolute path first makes every later implicit import
resolve to them. The CRT is backward compatible, so nothing else regresses.

Import this before torch / ultralytics / onnx.
"""

import ctypes

SYSTEM32 = r"C:\Windows\System32"


def apply():
    """Preload the newer CRT. Returns the DLLs that were loaded."""
    loaded = []
    for name in ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll"):
        try:
            ctypes.WinDLL(f"{SYSTEM32}\\{name}")
            loaded.append(name)
        except OSError:
            pass
    return loaded


apply()
