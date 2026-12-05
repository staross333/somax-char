"""Diagnose detail-solve oscillation: run variants on a saved coarse fit."""
import sys
import numpy as np
import torch
import detail_solve
from fit_common import DEV, SomaFit
from fit_scan import prepare_scan
from gpu_query import SurfaceQuery

out = sys.argv[1]
sc = prepare_scan(sys.argv[2], out, 1.70, True)
scan_q = SurfaceQuery(sc["verts"], sc["faces"])
samples = torch.from_numpy(sc["samples"]).to(DEV)
sn = torch.from_numpy(sc["sample_normals"]).to(DEV)
fit = SomaFit(lods=("mid",))
ck = np.load(f"{out}/coarse.npz")
with torch.no_grad():
    for k in ("betas", "scales", "log_gs", "pose", "transl"):
        getattr(fit, k).copy_(torch.from_numpy(ck[k]).to(DEV))
fit.cache_identity("mid")

orig_closest = SurfaceQuery.closest


def run(name, **kw):
    hist, moves, prev = [], [], [None]

    def cb(r, n, m, v):
        hist.append(m["fwd_mm"])
        if prev[0] is not None:
            moves.append(np.abs(v - prev[0]).max(1).mean() * 1000)
        prev[0] = v
        # unbiased metric: all data vertices, distance to scan surface after this round
        vt = torch.from_numpy(v).to(DEV)[fit.data_mask]
        cp, _, _, _ = scan_q.closest(vt)
        hist[-1] = (hist[-1], float((vt - cp).norm(dim=1).mean() * 1000))
    detail_solve.solve_detail(fit, scan_q, kw.pop("samples", samples), kw.pop("sn", sn), rounds=12,
                              on_round=cb, **kw)
    print(f"{name:14s} after-solve all-vert mean: " + " ".join(f"{h[1]:.2f}" for h in hist))
    print(f"{'':14s} mean vertex move per round:  " + " ".join(f"{m:.2f}" for m in moves))


run("default")
run("prox=0.3", prox=0.3)
run("smooth 0.5", smoothness=0.5)
sys.exit()
frames = []
detail_solve.solve_detail(fit, scan_q, samples, sn, rounds=12, on_round=lambda r, n, m, v: frames.append(v))
mv = np.linalg.norm(frames[5] - frames[4], axis=1)
w = fit.layer.public_skinning_weights().cpu().numpy()
jn = list(fit.layer.public_joint_names)
dom = w.argmax(1)
print("move r4->r5: mean %.2fmm, p99 %.2fmm, max %.2fmm" % (mv.mean() * 1e3, np.percentile(mv, 99) * 1e3, mv.max() * 1e3))
agg = {}
for j in np.unique(dom):
    sel = dom == j
    agg[jn[j]] = (mv[sel].mean() * 1e3, sel.sum())
for k, (m, n) in sorted(agg.items(), key=lambda x: -x[1][0])[:10]:
    print(f"  {k:16s} mean move {m:.2f}mm  ({n} verts)")
# is the motion coherent (rigid-ish drift) or noisy?
d = frames[5] - frames[4]
print("mean displacement vector (mm):", np.round(d.mean(0) * 1e3, 3))
