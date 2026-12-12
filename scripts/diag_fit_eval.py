"""Two-sided final-fit error by height band: model->scan (fit) and scan->model (cover), in mm.

usage: python scripts/diag_fit_eval.py scanprep.npz fitdir [fitdir ...]
"""
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh

sys.path.insert(0, str(Path(__file__).parent))
from gpu_query import SurfaceQuery  # noqa: E402

sc = np.load(sys.argv[1])
s = torch.from_numpy(sc["samples"]).cuda()
scan_q = SurfaceQuery(sc["verts"], sc["faces"])
y0, y1 = sc["verts"][:, 1].min(), sc["verts"][:, 1].max()
bands = [("feet", 0, .06), ("shins", .06, .28), ("thighs", .28, .50), ("torso", .50, .82), ("head", .82, 1.01)]
for fd in sys.argv[2:]:
    m = trimesh.load(Path(fd) / "fit_posed.obj", process=False)
    v = torch.from_numpy(np.asarray(m.vertices, np.float32)).cuda()
    mq = SurfaceQuery(v, torch.from_numpy(np.asarray(m.faces, np.int64)).cuda())
    cp, _, _, _ = scan_q.closest(v)
    df = (v - cp).norm(dim=1).cpu().numpy() * 1000
    cp2, _, _, _ = mq.closest(s)
    db = (s - cp2).norm(dim=1).cpu().numpy() * 1000
    hv = (v[:, 1].cpu().numpy() - y0) / (y1 - y0)
    hs = (sc["samples"][:, 1] - y0) / (y1 - y0)
    row = "  ".join(f"{n}: {df[(hv >= a) & (hv < b)].mean():4.1f}/{db[(hs >= a) & (hs < b)].mean():4.1f}"
                    for n, a, b in bands)
    print(f"{fd:28s} all {df.mean():.2f}/{db.mean():.2f}   {row}")
