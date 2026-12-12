"""Close-up of the feet of final fits (one row per fit dir), front + side, mesh only.

usage: python scripts/diag_feet_zoom.py out.png fitdir1 [fitdir2 ...]
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).parent))
from viz import mesh_layer, render_view  # noqa: E402

rows = []
for fd in sys.argv[2:]:
    m = trimesh.load(Path(fd) / "fit_posed.obj", process=False)
    v, f = np.asarray(m.vertices), np.asarray(m.faces)
    lo, hi = v.min(0), v.max(0)
    sel = v[:, 1] < lo[1] + 0.35
    blo, bhi = v[sel].min(0), v[sel].max(0)
    lay = [mesh_layer(v, f, (225, 190, 170), 400000)]
    keep = lay[0][0][:, 1] < lo[1] + 0.35
    lay = [(lay[0][0][keep], lay[0][1][keep], lay[0][2])]
    rows.append(np.hstack([render_view(lay, a, 500, (blo, bhi)) for a in ("front", "side")]))
cv2.imwrite(sys.argv[1], np.vstack(rows))
