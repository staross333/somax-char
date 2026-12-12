"""Render the fitted rest mesh skinned into the display A-pose at a few amounts (front + side).

usage: python scripts/diag_display_pose_view.py jobs/<id> [amount ...]
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import display_pose as dp  # noqa: E402
from viz import mesh_layer, render_view  # noqa: E402

fd = Path(sys.argv[1]) / "fit"
zoom = "--zoom" in sys.argv  # upper body only
amounts = [float(a) for a in sys.argv[2:] if a != "--zoom"] or [0.0, 0.5, 1.0]
pkg = np.load(fd / "package.npz")
bw, par, names, corr = dp.load_for_package(fd / "package.npz")
v = pkg["mid_verts"].astype(np.float64)
W = pkg["mid_weights"].astype(np.float64)
tri = []
fvi, fvc = pkg["mid_fvi"], pkg["mid_fvc"]
o = 0
for c in fvc:
    f = fvi[o:o + c]
    tri += [[f[0], f[k], f[k + 1]] for k in range(1, c - 1)]
    o += c
tri = np.array(tri)
cols = []
for a in amounts:
    G = dp.pose_world(bw, par, names, corr, a)
    S = G @ np.linalg.inv(bw)
    vh = np.concatenate([v, np.ones((len(v), 1))], 1)
    pv = np.einsum("vj,jab,vb->va", W, S, vh)[:, :3]
    lay = [mesh_layer(pv, tri, (225, 190, 170), 150000)]
    lo, hi = v.min(0) - 0.15, v.max(0) + 0.15
    if zoom:  # top 40 % of the body, square
        lo = np.array([-0.2, v[:, 1].max() - 0.4 * np.ptp(v[:, 1]), -0.2])
        hi = np.array([0.2, v[:, 1].max() + 0.02, 0.2])
    cols.append(np.concatenate([render_view(lay, "front", 600, (lo, hi)), render_view(lay, "side", 600, (lo, hi))], 0))
# reference: the fit in the scan's own pose, moved onto the rest mesh's feet / centre
ps = pkg["posed_mid"].astype(np.float64)
ps = ps - [ps[:, 0].mean() - v[:, 0].mean(), ps[:, 1].min() - v[:, 1].min(), ps[:, 2].mean() - v[:, 2].mean()]
lay = [mesh_layer(ps, tri, (170, 200, 230), 150000)]
cols.append(np.concatenate([render_view(lay, "front", 600, (lo, hi)), render_view(lay, "side", 600, (lo, hi))], 0))
(fd / "diag").mkdir(exist_ok=True)
cv2.imwrite(str(fd / "diag" / "display_pose.png"), np.concatenate(cols, 1)[..., ::-1])
print("wrote", fd / "diag" / "display_pose.png", "amounts", amounts)
