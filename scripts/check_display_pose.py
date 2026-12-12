"""Checks for display_pose.py on a fitted job: scan-pose joints vs SOMA, then the corrected pose's posture.

usage: python scripts/check_display_pose.py jobs/<id>
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import display_pose as dp  # noqa: E402
from fit_common import DEV, SomaFit, ensure_scan_world  # noqa: E402

fd = Path(sys.argv[1]) / "fit"
pkg = np.load(fd / "package.npz")
names = [str(n) for n in pkg["joint_names"]]
par = pkg["parents"].astype(int)
bw = pkg["bind_world"].astype(np.float64)
ix = {n: i for i, n in enumerate(names)}

sw = np.load(ensure_scan_world(fd))
prm = np.load(fd / "params.npz")
fit = SomaFit(lods=("mid",))
with torch.no_grad():
    for k in ("betas", "scales", "log_gs", "pose", "transl"):
        getattr(fit, k).copy_(torch.from_numpy(prm[k]).to(DEV))
    _, j = fit.posed(lod="mid")
print("scan_world joints vs SOMA posed joints, max err mm:", np.abs(sw[1:, :3, 3] - j.cpu().numpy()).max() * 1000)


def report(lab, W):
    g = lambda n: W[ix[n], :3, 3]
    pitch = lambda a, b: np.degrees(np.arctan2((g(b) - g(a))[2], (g(b) - g(a))[1]))
    up, fo = g("LeftForeArm") - g("LeftArm"), g("LeftHand") - g("LeftForeArm")
    bend = np.degrees(np.arccos(up @ fo / np.linalg.norm(up) / np.linalg.norm(fo)))
    arm = g("LeftHand") - g("LeftArm")
    cl = g("LeftArm") - g("LeftShoulder")
    ua = g("LeftForeArm") - g("LeftArm")
    print(f"{'':10s} clavicle elevation {np.degrees(np.arctan2(cl[1], abs(cl[0]))):5.1f}  "
          f"upper arm abduction from vertical {np.degrees(np.arctan2(abs(ua[0]), -ua[1])):5.1f}  "
          f"shoulder joint above chest {(g('LeftArm')[1] - g('Chest')[1]) * 1000:4.0f}mm")
    print(f"{lab:10s} hips->chest {pitch('Hips', 'Chest'):5.1f}  chest->neck {pitch('Chest', 'Neck1'):5.1f}"
          f"  neck->head {pitch('Neck1', 'Head'):5.1f}  elbow bend {bend:5.1f}  arm fwd {np.degrees(np.arctan2(arm[2], -arm[1])):5.1f}"
          f"  L/R foot moved {np.linalg.norm(W[ix['LeftFoot'], :3, 3] - bw[ix['LeftFoot'], :3, 3]) * 1000:.1f}/"
          f"{np.linalg.norm(W[ix['RightFoot'], :3, 3] - bw[ix['RightFoot'], :3, 3]) * 1000:.1f}mm")


report("scan", sw)
_, _, _, corr = dp.load_for_package(fd / "package.npz")
for amt in (0.0, 0.5, 1.0):
    report(f"amount {amt}", dp.pose_world(bw, par, names, corr, amt))
print("largest corrections (deg):", sorted(((round(float(np.degrees(np.linalg.norm(c))), 1), n) for n, c in zip(names, corr)),
                                            reverse=True)[:12])
