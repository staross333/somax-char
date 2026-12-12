"""Side-view overlay of the SOMA template rest (blue) and the fitted rest (red), height-normalised, pelvis-aligned.

usage: python scripts/diag_apose_overlay.py jobs/<id> [other.obj]
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import trimesh

sys.path.insert(0, str(Path(__file__).parent))
from fit_common import SomaFit  # noqa: E402
from viz import mesh_layer, render_view  # noqa: E402

fd = Path(sys.argv[1]) / "fit"
fit = SomaFit(lods=("mid",))
faces = fit.faces.cpu().numpy()
with torch.no_grad():
    tmpl = fit.rest(lod="mid").cpu().numpy()
final = np.asarray(trimesh.load(sys.argv[2] if len(sys.argv) > 2 else fd / "fit_rest.obj", process=False).vertices)
hips = fit.lod["mid"].ids_for(lambda n: n == "Hips").cpu().numpy()


def norm(v):
    v = (v - [0, v[:, 1].min(), 0]) / np.ptp(v[:, 1])
    c = v[hips].mean(0)
    return v - [c[0], 0, c[2]]


layers = [mesh_layer(norm(tmpl), faces, (120, 140, 235), 200000), mesh_layer(norm(final), faces, (235, 110, 110), 200000)]
allp = np.concatenate([l[0] for l in layers])
b = (allp.min(0), allp.max(0))
img = np.concatenate([render_view(layers[:1], "side", 800, b), render_view(layers[1:], "side", 800, b),
                      render_view(layers, "side", 800, b)], 1)
cv2.imwrite(str(fd / "diag" / "rest_overlay.png"), img[..., ::-1])
print("wrote", fd / "diag" / "rest_overlay.png")
