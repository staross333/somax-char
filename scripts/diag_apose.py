"""Diagnose an ugly rest (A-pose): is the posture in the identity (betas/scales) or in the detail offsets D?

rest = identity_rest(betas, scales, gs) + D, with D solved through the fitted scan pose. Any pose error
(the coarse skeleton not matching the scan's posture) is absorbed by D and shows up in the rest pose.
usage: python scripts/diag_apose.py jobs/<id>
"""
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh

sys.path.insert(0, str(Path(__file__).parent))
from fit_common import DEV, POSE_JOINTS, SomaFit  # noqa: E402

fd = Path(sys.argv[1]) / "fit"
p = np.load(fd / "params.npz")
fit = SomaFit(lods=("mid",))
with torch.no_grad():
    for k in ("betas", "scales", "log_gs", "pose", "transl"):
        getattr(fit, k).copy_(torch.from_numpy(p[k]).to(DEV))
    base = fit.rest(lod="mid").cpu().numpy()
D = p["offsets"]
mag = np.linalg.norm(D, axis=1) * 1000

print("-- fitted scan pose (deg) --")
for n in POSE_JOINTS:
    aa = p["pose"][0, fit.names.index(n)]
    print(f"  {n:14s} {np.degrees(np.linalg.norm(aa)):6.1f}  axis {np.round(aa / (np.linalg.norm(aa) + 1e-9), 2)}")

print("\n-- detail offsets |D| (mm) by dominant joint --")
ld = fit.lod["mid"]
W = ld.weights.cpu().numpy()
dom = W.argmax(1)
rows = []
for j, n in enumerate(ld.joint_names):
    sel = dom == j
    if sel.sum() > 30:
        rows.append((mag[sel].mean(), n, sel.sum(), np.percentile(mag[sel], 95), D[sel].mean(0) * 1000))
for m, n, c, p95, mean_vec in sorted(rows, reverse=True)[:20]:
    print(f"  {n:16s} n={c:5d} mean {m:6.1f}  p95 {p95:6.1f}  mean vec (x,y,z) {np.round(mean_vec, 1)}")
print(f"  ALL mean {mag.mean():.1f} p95 {np.percentile(mag, 95):.1f} max {mag.max():.1f}")

out = fd / "diag"
out.mkdir(exist_ok=True)
faces = fit.faces.cpu().numpy()
trimesh.Trimesh(base, faces, process=False).export(out / "rest_identity_only.obj")
print("\nwrote", out / "rest_identity_only.obj", "(rest without D: compare with fit_rest.obj)")
