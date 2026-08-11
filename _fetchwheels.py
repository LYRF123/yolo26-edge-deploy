"""Download wheels via urllib, bypassing pip's broken TLS on this box.

pip cannot reach any index here (SSLZeroReturnError) while urllib in the same
interpreter fetches PyPI fine. So: resolve the newest wheel this interpreter can
actually install, download it, and let pip install offline from _wheels/.
"""

import json
import sys
import urllib.request
from pathlib import Path

from packaging.specifiers import SpecifierSet
from packaging.version import Version

PKGS = sys.argv[1:] or ["onnx", "onnxslim"]
WHEELS = Path(__file__).parent / "_wheels"
PY = f"{sys.version_info.major}.{sys.version_info.minor}"
TAGS = (f"cp{sys.version_info.major}{sys.version_info.minor}", "abi3", "py3", "py2.py3")


def compatible(filename):
    """True if the wheel's tags match this interpreter (win_amd64 or pure-python)."""
    if not filename.endswith(".whl"):
        return False
    parts = filename[:-4].split("-")
    pytag, plat = parts[-3], parts[-1]
    if plat not in ("any", "win_amd64"):
        return False
    return any(t in pytag.split(".") for t in TAGS)


def newest_wheel(pkg, pin=None):
    """Newest release of pkg with a wheel installable on this interpreter.

    A pinned version restricts the search to that release, for cases where the
    newest one resolves to dependencies this env cannot satisfy.
    """
    with urllib.request.urlopen(f"https://pypi.org/pypi/{pkg}/json", timeout=60) as r:
        releases = json.load(r)["releases"]
    if pin:
        releases = {pin: releases.get(pin, [])}

    for ver in sorted(releases, key=Version, reverse=True):
        for file in releases[ver]:
            if file["yanked"] or not compatible(file["filename"]):
                continue
            spec = file.get("requires_python") or ""
            if spec and Version(PY) not in SpecifierSet(spec):
                continue
            return ver, file["url"], file["filename"]
    return None


def main():
    WHEELS.mkdir(exist_ok=True)
    for spec in PKGS:
        pkg, _, pin = spec.partition("==")
        found = newest_wheel(pkg, pin or None)
        if not found:
            print(f"FAIL {spec}: no wheel for python {PY} / win_amd64")
            continue
        ver, url, filename = found
        dest = WHEELS / filename
        if dest.exists():
            print(f"HAVE {pkg} {ver}  {filename}")
            continue
        print(f"GET  {pkg} {ver}  {filename}")
        urllib.request.urlretrieve(url, dest)
        print(f"     -> {dest.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
