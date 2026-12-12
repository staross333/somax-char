"""Where is the final fit far from the scan? Signed distance (dist.npy, + = model outside the scan) by dominant joint.

usage: python scripts/diag_fit_regions.py <fit dir> [<fit dir> ...]   (compare runs side by side)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from fit_common import SomaFit  # noqa: E402

fit = SomaFit(lods=("mid",))
ld = fit.lod["mid"]
W = ld.weights.cpu().numpy()
dom = W.argmax(1)
wmax = W.max(1)
hand_w = ld.weight_sum(lambda n: "Hand" in n).cpu().numpy()
runs = [(Path(d), np.load(Path(d) / "dist.npy") * 1000) for d in sys.argv[1:]]
print("per region: mean |d| / p95 |d| / % verts > 5mm / mean signed (+ outside)   [mm]")
rows = []
for j, n in enumerate(ld.joint_names):
    sel = dom == j
    if sel.sum() < 30:
        continue
    cells = []
    for _, d in runs:
        x = d[sel & np.isfinite(d)]
        if len(x) < 10:
            cells.append(None)
            continue
        cells.append((np.abs(x).mean(), np.percentile(np.abs(x), 95), (np.abs(x) > 5).mean() * 100, x.mean()))
    if cells[0]:
        rows.append((cells[0][1], n, sel.sum(), cells))
for _, n, c, cells in sorted(rows, reverse=True)[:16]:
    print(f"  {n:14s} n={c:5d} " + " | ".join("—" if x is None else f"{x[0]:4.1f} {x[1]:5.1f} {x[2]:4.0f}% {x[3]:+5.1f}" for x in cells))
# crease-like regions: vertices split between two joints (blend zones: glute fold, knee pit, wrist, lower back)
blend = wmax < 0.7
for path, d in runs:
    ok = np.isfinite(d)
    print(f"{path}: all mean {np.abs(d[ok]).mean():.2f}  p95 {np.percentile(np.abs(d[ok]), 95):.1f}   "
          f"joint-blend zones mean {np.abs(d[ok & blend]).mean():.2f} p95 {np.percentile(np.abs(d[ok & blend]), 95):.1f}   "
          f"near-hand (0.05<w<0.95) NaN {np.isnan(d[(hand_w > 0.05) & (hand_w < 0.95)]).mean() * 100:.0f}%")
