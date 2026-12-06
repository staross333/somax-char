"""Check that install.bat set everything up: packages, SOMA-X and its assets, frommhr, the SOMA layers.

    .venv\\Scripts\\python.exe scripts\\check_install.py

Exits non-zero, naming what is missing. The first run downloads SOMA-X's model assets from Hugging Face
(nvidia/soma-x, about 800 MB, cached in ~/.cache/huggingface), as the app's first fit would.
"""
import importlib
import importlib.util
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
failed = []


def check(what, fn):
    try:
        info = fn()
        print(f"[ok] {what}" + (f": {info}" if info else ""), flush=True)
    except Exception as e:  # noqa: BLE001
        failed.append(what)
        print(f"[!!] {what}: {e!r}", flush=True)
        traceback.print_exc(limit=2)


def real_file(p, min_bytes):
    """A downloaded file, not missing or a git-lfs pointer left by a skipped download."""
    p = ROOT / p
    if not p.is_file():
        raise FileNotFoundError(p)
    if p.stat().st_size < min_bytes:
        raise ValueError(f"{p} is only {p.stat().st_size} bytes (a git-lfs pointer?)")
    return f"{p.stat().st_size / 1e6:.1f} MB"


for mod in ("numpy", "scipy", "torch", "trimesh", "rtree", "cv2", "PIL", "pygltflib", "mediapipe",
            "pxr", "safetensors", "warp", "cholespy", "huggingface_hub", "soma"):
    check(f"import {mod}", lambda m=mod: getattr(importlib.import_module(m), "__version__", ""))


def torch_device():
    import torch
    return f"CUDA {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "CPU only (no CUDA)"


check("torch device", torch_device)
check("SOMA-X SOMA_neutral.npz", lambda: real_file("ext/SOMA-X/assets/SOMA_neutral.npz", 1 << 20))
check("SOMA-X SOMA_template_rig.usda", lambda: real_file("ext/SOMA-X/assets/SOMA_template_rig.usda", 1 << 20))
check("frommhr weights", lambda: real_file("ext/frommhr/frommhr.safetensors", 100 << 20))


def frommhr_loads():
    from face_reader import PACKAGE, load_predict
    predict = load_predict()
    predict.load_package(PACKAGE)
    return "package loaded"


check("frommhr predict.py", frommhr_loads)


def usd_rig():
    from pxr import Usd
    stage = Usd.Stage.Open(str(ROOT / "ext/SOMA-X/assets/SOMA_template_rig.usda"))
    return f"{sum(1 for _ in stage.Traverse())} prims"


check("SOMA template rig (USD)", usd_rig)


def soma_layers():
    from fit_common import get_layer
    out = []
    for lod in ("low", "mid"):
        layer = get_layer(lod)
        out.append(f"{lod} {layer.data_root.name}")
    return ", ".join(out)


check("SOMA layers (downloads nvidia/soma-x assets the first time)", soma_layers)


def server_imports():
    sys.path.insert(0, str(ROOT / "app"))
    import server  # noqa: F401  (also checks the scripts it imports at load time)
    return f"Blender {'found' if server.blender_found() else 'not found (only needed to export)'}"


check("app/server.py", server_imports)

print()
if failed:
    print(f"{len(failed)} check(s) failed: " + "; ".join(failed))
    sys.exit(1)
print("all checks passed")
