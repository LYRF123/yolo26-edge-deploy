"""Where do the MSVC runtime DLLs actually load from, and what version are they?"""
import ctypes
import ctypes.wintypes as w
import glob
import os
import sys

k32 = ctypes.WinDLL("kernel32", use_last_error=True)


def module_path(handle):
    buf = ctypes.create_unicode_buffer(1024)
    k32.GetModuleFileNameW(w.HMODULE(handle), buf, 1024)
    return buf.value


def file_version(path):
    ver = ctypes.WinDLL("version")
    size = ver.GetFileVersionInfoSizeW(path, None)
    if not size:
        return "?"
    buf = ctypes.create_string_buffer(size)
    ver.GetFileVersionInfoW(path, 0, size, buf)
    p = ctypes.c_void_p()
    ln = ctypes.c_uint()
    if not ver.VerQueryValueW(buf, "\\", ctypes.byref(p), ctypes.byref(ln)):
        return "?"
    # VS_FIXEDFILEINFO: dwSignature, dwStrucVersion, dwFileVersionMS, dwFileVersionLS
    fixed = (ctypes.c_uint * 4).from_address(p.value)
    ms, ls = fixed[2], fixed[3]
    return f"{ms >> 16}.{ms & 0xFFFF}.{ls >> 16}.{ls & 0xFFFF}"


print("--- 运行库实际加载位置与版本 ---")
for dll in ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll"):
    try:
        h = ctypes.CDLL(dll)._handle
        p = module_path(h)
        print(f"  {dll:<22} {file_version(p):<18} {p}")
    except OSError as e:
        print(f"  {dll:<22} 加载失败: {e}")

print("\n--- 环境目录里是否自带了这些 DLL（会抢先于系统目录）---")
envroot = os.path.dirname(sys.executable)
for d in (envroot, os.path.join(envroot, "Library", "bin"), os.path.join(envroot, "DLLs")):
    for pat in ("msvcp140*.dll", "vcruntime140*.dll"):
        for p in glob.glob(os.path.join(d, pat)):
            print(f"  {file_version(p):<18} {p}")

sysdll = r"C:\Windows\System32\msvcp140.dll"
if os.path.exists(sysdll):
    print(f"\n系统目录 msvcp140.dll 版本: {file_version(sysdll)}")
