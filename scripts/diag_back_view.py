"""Back view (hips / legs zoom) of fit_posed.obj from several fit dirs, side by side, to judge surface quality.

usage: python scripts/diag_back_view.py out.png <fit dir> [<fit dir> ...]
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).parent))
from viz import _shade  # noqa: E402

cols = []
for d in sys.argv[2:]:
    m = trimesh.load(Path(d) / "fit_posed.obj", process=False)
    v = np.asarray(m.vertices)
    h0, h1 = v[:, 1].min(), v[:, 1].max()
    lo = np.array([-0.25, h0 + 0.25 * (h1 - h0), 0])
    hi = np.array([0.25, h0 + 0.6 * (h1 - h0), 0])
    p, fid = trimesh.sample.sample_surface(m, 600000, seed=0)
    n = m.face_normals[fid]
    res = 700
    s = _shade(p, n, np.array([0.3, 0.4, -1.0]) / np.linalg.norm([0.3, 0.4, -1.0]))  # from behind, raking light
    px = ((-(p[:, 0] - (lo[0] + hi[0]) / 2)) / (hi[0] - lo[0]) + 0.5) * (res - 1)  # mirrored: seen from the back
    py = (0.5 - (p[:, 1] - (lo[1] + hi[1]) / 2) / (hi[1] - lo[1])) * (res - 1)
    img = np.full((res, res, 3), 255, np.uint8)
    zb = np.full((res, res), np.inf)
    ok = (px >= 0) & (px < res) & (py >= 0) & (py < res)
    for x, y, z, c in zip(px[ok].astype(int), py[ok].astype(int), p[ok, 2], s[ok]):
        if z < zb[y, x]:
            zb[y, x] = z
            img[y, x] = np.clip(np.array([210, 190, 175]) * c, 0, 255)
    cv2.putText(img, Path(d).name, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    cols.append(img)
cv2.imwrite(sys.argv[1], np.concatenate(cols, 1)[..., ::-1])
print("wrote", sys.argv[1])
