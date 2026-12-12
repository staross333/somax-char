"""Overlay a job's coarse fit (blue) and final fit (red) on the scan (grey): front + side views.

usage: python scripts/diag_legs_view.py jobs/<id> out.png
"""
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh

sys.path.insert(0, str(Path(__file__).parent))
from fit_common import DEV, SomaFit  # noqa: E402
from viz import mesh_layer, save_views  # noqa: E402

job = Path(sys.argv[1])
fd = job / "fit"
ck = np.load(fd / "coarse.npz")
sc = np.load(sorted(fd.glob("scanprep_*.npz"), key=lambda f: f.stat().st_mtime)[-1])
fit = SomaFit(lods=("mid",))
with torch.no_grad():
    for k in ("betas", "scales", "log_gs", "pose", "transl"):
        getattr(fit, k).copy_(torch.from_numpy(ck[k]).to(DEV))
    v, _ = fit.posed(lod="mid")
faces = fit.faces.cpu().numpy()
coarse = v.cpu().numpy()
final = np.asarray(trimesh.load(fd / "fit_posed.obj", process=False).vertices)
scan = (sc["samples"], sc["sample_normals"], (190, 190, 190))
save_views(sys.argv[2], [scan, (coarse[::2], None, (60, 60, 220))])
save_views(sys.argv[2].replace(".png", "_final.png"), [scan, mesh_layer(final, faces, (220, 60, 60), 80000)])
