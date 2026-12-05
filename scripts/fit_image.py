"""Fit SOMA to a single front-view full-body image via silhouette (orthographic camera).

Depth is unobserved: only the PCA shape prior decides body thickness. Offsets are
restricted to be left/right symmetric and get no depth signal.
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

from fit_common import DEV, SomaFit, build_package, robust
from viz import mesh_layer, save_views

ap = argparse.ArgumentParser()
ap.add_argument("image")
ap.add_argument("--out", default="out/image")
ap.add_argument("--height", type=float, default=1.68, help="assumed height (m) incl. hair")
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

# ---- silhouette
img = cv2.imread(args.image, cv2.IMREAD_COLOR)
H, W = img.shape[:2]
fg = (255 - img.min(axis=2)) > 28
fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
n, lab, stats, _ = cv2.connectedComponentsWithStats(fg)
fg = (lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
flood = fg.copy()
cv2.floodFill(flood, np.zeros((H + 2, W + 2), np.uint8), (0, 0), 1)
fg = fg | (1 - flood)  # fill holes
cv2.imwrite(str(out / "mask.png"), fg * 255)
ys, xs = np.nonzero(fg)
top, bot = ys.min(), ys.max()
k = args.height / (bot - top)  # metres per pixel
cx = (xs.min() + xs.max()) / 2
to_m = lambda px, py: np.stack([(px - cx) * k, (bot - py) * k], 1)
stride = 3
sel = (ys % stride == 0) & (xs % stride == 0)
mpts = to_m(xs[sel].astype(float), ys[sel].astype(float))
contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
cpts = to_m(*contours[0][:, 0, :].T.astype(float))[::2]
mpts_t = torch.from_numpy(mpts).float().to(DEV)
cpts_t = torch.from_numpy(cpts).float().to(DEV)
mtree = cKDTree(mpts)
print(f"mask pts {len(mpts)}, contour pts {len(cpts)}, {k*1000:.2f} mm/px")
np.savez(out / "camera.npz", k=k, cx=cx, bot=bot, H=H, W=W)

fit = SomaFit()
# no free-form offsets on the head (hair would inflate the skull)
_w = fit.layer.public_skinning_weights()
_jn = list(fit.layer.public_joint_names)
_hc = [i for i, n in enumerate(_jn) if n in ("Head", "HeadEnd", "Jaw", "LeftEye", "RightEye", "Neck2")]
fit.free = fit.free * (1 - _w[:, _hc].sum(1).clamp(0, 1))


def nn2(src, tree, tgt):
    _, idx = tree.query(src.detach().cpu().numpy())
    return (src - tgt[torch.from_numpy(idx).to(DEV)]).norm(dim=1)


def nn2_rev(tgt, src):
    _, idx = cKDTree(src.detach().cpu().numpy()).query(tgt.cpu().numpy())
    return (tgt - src[torch.from_numpy(idx).to(DEV)]).norm(dim=1)


# ---- init: arms down ~A-pose, align feet/centre
for side in ("Left", "Right"):
    fit.set_joint(f"{side}Arm", fit.find_down_axis(f"{side}Arm", f"{side}Hand", 0.8))
with torch.no_grad():
    v0, _ = fit.posed()
    fit.transl[0, 0] -= v0[:, 0].mean()
    fit.transl[0, 1] += -v0[:, 1].min()


def run(stage, params, iters, use_off=False, w_lap=0.0, delta=0.02, w_cont=1.0):
    opt = torch.optim.Adam(params)
    t0 = time.time()
    for it in range(iters):
        opt.zero_grad()
        v, _ = fit.posed(use_offsets=use_off, symmetric=True)
        p = v[fit.data_mask][:, :2]
        d_fwd = nn2(p, mtree, mpts_t)
        d_bwd = nn2_rev(mpts_t, p)
        d_con = nn2_rev(cpts_t, p)
        loss = robust(d_fwd, delta) + robust(d_bwd, delta) + w_cont * robust(d_con, delta)
        loss = loss + fit.reg_terms(w_beta=3e-4)
        if use_off:
            loss = loss + w_lap * fit.lap_term(symmetric=True)
        loss.backward()
        opt.step()
        if it % 50 == 0 or it == iters - 1:
            print(f"[{stage}] {it:4d} loss {loss.item():.5f} in {d_fwd.mean().item()*1000:.1f}mm "
                  f"cover {d_bwd.mean().item()*1000:.1f}mm contour {d_con.mean().item()*1000:.1f}mm "
                  f"({time.time()-t0:.0f}s)", flush=True)


def overlay(path, v):
    """Draw projected model points over the photo."""
    vis = img.copy()
    pv = v[:, :2]
    px = (pv[:, 0] / k + cx).astype(int)
    py = (bot - pv[:, 1] / k).astype(int)
    ok = (px >= 0) & (px < W) & (py >= 0) & (py < H)
    vis[py[ok], px[ok]] = (0.5 * vis[py[ok], px[ok]] + 0.5 * np.array([60, 200, 60])).astype(np.uint8)
    cv2.imwrite(str(path), vis)


run("A-pose", [{"params": [fit.transl], "lr": 5e-3}, {"params": [fit.pose], "lr": 1e-2}], 200, delta=1.0)
run("B-shape", [{"params": [fit.transl], "lr": 2e-3}, {"params": [fit.pose], "lr": 5e-3},
                {"params": [fit.betas], "lr": 5e-2}, {"params": [fit.scales], "lr": 5e-3},
                {"params": [fit.log_gs], "lr": 3e-3}], 500)
with torch.no_grad():
    overlay(out / "01_shape_overlay.png", fit.posed()[0].cpu().numpy())
run("C-detail", [{"params": [fit.offsets], "lr": 1e-3}, {"params": [fit.transl], "lr": 5e-4}],
    400, use_off=True, w_lap=2e3)

faces = fit.faces.cpu().numpy()
with torch.no_grad():
    vC = fit.posed(use_offsets=True, symmetric=True)[0].cpu().numpy()
    rest = fit.rest(use_offsets=True, symmetric=True).cpu().numpy()
overlay(out / "02_detail_overlay.png", vC)
save_views(out / "03_fit_only.png", [mesh_layer(vC, faces, (225, 190, 170))])
save_views(out / "04_rest.png", [mesh_layer(rest, faces, (225, 190, 170))])
np.savez(out / "params.npz", betas=fit.betas.detach().cpu().numpy(), scales=fit.scales.detach().cpu().numpy(),
         log_gs=fit.log_gs.detach().cpu().numpy(), pose=(fit.pose * fit.pose_mask).detach().cpu().numpy(),
         transl=fit.transl.detach().cpu().numpy(), offsets=fit.eff_offsets(True).detach().cpu().numpy())
build_package(fit, out / "package.npz", symmetric=True, extra=dict(posed_mid=vC.astype(np.float32)))
print("done")
