"""Close-up of the left arm in rest: template / identity-only / final, looking along the arm's side.

usage: python scripts/diag_apose_elbow.py jobs/<id>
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
ident = np.asarray(trimesh.load(fd / "diag" / "rest_identity_only.obj", process=False).vertices)
final = np.asarray(trimesh.load(fd / "fit_rest.obj", process=False).vertices)
arm = fit.lod["mid"].ids_for(lambda n: n.startswith("LeftArm") or n.startswith("LeftForeArm")
                             or n.startswith("LeftHand"), 0.3).cpu().numpy()
rows = []
for v, rgb in ((tmpl, (120, 140, 235)), (ident, (220, 190, 160)), (final, (235, 110, 110))):
    keep = np.zeros(len(v), bool)
    keep[arm] = True
    f = faces[keep[faces].all(1)]
    lay = [mesh_layer(v, f, rgb, 120000)]
    rows.append(np.concatenate([render_view(lay, "front", 500), render_view(lay, "side", 500)], 1))
cv2.imwrite(str(fd / "diag" / "rest_arm.png"), np.concatenate(rows, 0)[..., ::-1])
print("wrote", fd / "diag" / "rest_arm.png")
