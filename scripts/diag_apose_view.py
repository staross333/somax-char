"""Render rest meshes side by side: template (betas=0, scales=1), identity-only, final rest (identity + D).

usage: python scripts/diag_apose_view.py jobs/<id>
"""
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh

sys.path.insert(0, str(Path(__file__).parent))
from fit_common import DEV, SomaFit  # noqa: E402
from viz import mesh_layer, save_views  # noqa: E402

fd = Path(sys.argv[1]) / "fit"
fit = SomaFit(lods=("mid",))
faces = fit.faces.cpu().numpy()
with torch.no_grad():
    tmpl = fit.rest(lod="mid").cpu().numpy()
ident = np.asarray(trimesh.load(fd / "diag" / "rest_identity_only.obj", process=False).vertices)
final = np.asarray(trimesh.load(fd / "fit_rest.obj", process=False).vertices)
# normalise height so the shapes are comparable, place side by side along x
layers = []
for k, (v, rgb) in enumerate([(tmpl, (170, 170, 220)), (ident, (220, 190, 160)), (final, (220, 140, 140))]):
    v = (v - v.min(0) * [0, 1, 0]) / np.ptp(v[:, 1])
    v = v - [v[:, 0].mean() - k * 0.0, 0, v[:, 2].mean() - k * 0.6]
    layers.append(mesh_layer(v, faces, rgb, 80000))
save_views(fd / "diag" / "rest_compare.png", layers)
print("wrote", fd / "diag" / "rest_compare.png")
