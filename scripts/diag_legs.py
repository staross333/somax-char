"""Diagnose a fit's limbs: fitted bone scales, per-region scan distance, joint heights vs scan.

usage: python scripts/diag_legs.py jobs/<id>
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from fit_common import DEV, SomaFit  # noqa: E402
from gpu_query import SurfaceQuery  # noqa: E402

job = Path(sys.argv[1])
fd = job / "fit"
p = np.load(fd / "params.npz")
ck = np.load(fd / "coarse.npz")
scan_prep = sorted(fd.glob("scanprep_*.npz"), key=lambda f: f.stat().st_mtime)[-1]
sc = np.load(scan_prep)
print("scan prep:", scan_prep.name, "scale", float(sc["scale"]))

fit = SomaFit(lods=("mid",))
names = fit.layer.scale_param_names
print("\n-- bone scales (coarse) --")
for n, s in zip(names, ck["scales"][0]):
    if not any(k in n for k in ("Index", "Middle", "Ring", "Pinky", "Thumb")):
        print(f"  {n:16s} {s:.3f}")
print("global scale", float(np.exp(ck["log_gs"][0])))
print("betas |max|", float(np.abs(ck["betas"]).max()), "norm", float(np.linalg.norm(ck["betas"])))

with torch.no_grad():
    for k in ("betas", "scales", "log_gs", "pose", "transl"):
        getattr(fit, k).copy_(torch.from_numpy(ck[k]).to(DEV))
    v, j = fit.posed(lod="mid")
q = SurfaceQuery(sc["verts"], sc["faces"])
cp, _, _, _ = q.closest(v)
d = (v - cp).norm(dim=1).cpu().numpy() * 1000

ld = fit.lod["mid"]
regions = {
    "feet": lambda n: "Foot" in n or "Toe" in n,
    "shins": lambda n: "Shin" in n,
    "thighs": lambda n: n in ("LeftLeg", "RightLeg"),
    "hips": lambda n: n == "Hips",
    "spine": lambda n: n.startswith("Spine") or n == "Chest",
    "arms": lambda n: "Arm" in n,
    "head": lambda n: n in ("Head", "Neck1", "Neck2"),
}
print("\n-- coarse fit, model->scan distance (mm) by region --")
for r, pred in regions.items():
    ids = ld.ids_for(pred).cpu().numpy()
    print(f"  {r:8s} mean {d[ids].mean():6.1f}  p95 {np.percentile(d[ids], 95):6.1f}  n={len(ids)}")

jn = list(fit.layer.public_joint_names)
jj = j.cpu().numpy()
print("\n-- joint heights (m) --")
for n in ("Hips", "LeftLeg", "LeftShin", "LeftFoot", "LeftToeBase", "Head"):
    if n in jn:
        print(f"  {n:12s} y={jj[jn.index(n), 1]:.3f}")
vy = v[:, 1].cpu().numpy()
print(f"  model min y {vy.min():.3f}   scan min y {sc['verts'][:, 1].min():.3f}")
print(f"  model max y {vy.max():.3f}   scan max y {sc['verts'][:, 1].max():.3f}")
# leg length proxy on the scan: crotch height = lowest scan point between the legs near centre x
s = sc["samples"]
cx = float(ck["transl"][0, 0])
mid = s[np.abs(s[:, 0] - cx) < 0.01]
print(f"  scan points near centre-line: lowest y {mid[:, 1].min():.3f} (crotch proxy)")
print(f"  model crotch proxy: {vy[np.abs(v[:, 0].cpu().numpy() - cx) < 0.01].min():.3f}")
