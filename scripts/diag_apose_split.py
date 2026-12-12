"""Which identity parameter bakes posture into the rest pose? Renders rest with betas only / scales only / both,
and measures torso pitch + shoulder protraction from the bind skeleton of each.

usage: python scripts/diag_apose_split.py jobs/<id> [params.npz|coarse.npz]
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from fit_common import DEV, SomaFit  # noqa: E402
from viz import mesh_layer, save_views  # noqa: E402

fd = Path(sys.argv[1]) / "fit"
p = np.load(fd / (sys.argv[2] if len(sys.argv) > 2 else "params.npz"))
fit = SomaFit(lods=("mid",))
faces = fit.faces.cpu().numpy()
names = list(fit.layer.public_joint_names)

print("-- bone scales (non-finger, |s-1|>0.03) --")
for n, s in zip(fit.layer.scale_param_names, p["scales"][0]):
    if abs(s - 1) > 0.03 and not any(k in n for k in ("Index", "Middle", "Ring", "Pinky", "Thumb")):
        print(f"  {n:18s} {s:.3f}")
print("global scale", float(np.exp(p["log_gs"][0])), " |betas|", float(np.linalg.norm(p["betas"])),
      " max", float(np.abs(p["betas"]).max()))


def joints_world():
    v = fit.layer.public_rig_view().bind_transforms_world
    v = v[0] if v.ndim == 4 else v
    return v[:, :3, 3].cpu().numpy()


def angle_fwd(a, b):
    """Forward pitch (deg) of segment a->b from vertical; +z is forward."""
    d = b - a
    return np.degrees(np.arctan2(d[2], d[1]))


variants = {"template": (0, 1), "betas only": (1, 0), "scales only": (0, 1 + 0), "both": (1, 1)}
cfgs = [("template", False, False), ("betas only", True, False), ("scales only", False, True), ("both", True, True)]
layers = []
for k, (lab, ub, us) in enumerate(cfgs):
    with torch.no_grad():
        fit.betas.copy_(torch.from_numpy(p["betas"] if ub else np.zeros_like(p["betas"])).to(DEV))
        fit.scales.copy_(torch.from_numpy(p["scales"] if us else np.ones_like(p["scales"])).to(DEV))
        fit.log_gs.copy_(torch.from_numpy(p["log_gs"]).to(DEV))
        v = fit.rest(lod="mid").cpu().numpy()
    J = joints_world()
    g = lambda n: J[names.index(n)]
    sh = 0.5 * (g("LeftArm") + g("RightArm"))
    print(f"{lab:12s} hips->chest {angle_fwd(g('Hips'), g('Chest')):6.1f}  chest->neck {angle_fwd(g('Chest'), g('Neck1')):6.1f}"
          f"  neck->head {angle_fwd(g('Neck1'), g('Head')):6.1f}  shoulder z - chest z {(sh[2] - g('Chest')[2]) * 1000:6.1f}mm"
          f"  elbow z - shoulder z {(g('LeftForeArm')[2] - g('LeftArm')[2]) * 1000:6.1f}mm")
    h = np.ptp(v[:, 1])
    v = (v - [v[:, 0].mean(), v[:, 1].min(), v[:, 2].mean()]) / h - [0, 0, k * 0.6]
    layers.append(mesh_layer(v, faces, [(170, 170, 220), (220, 190, 160), (160, 210, 160), (220, 140, 140)][k], 80000))
save_views(fd / "diag" / "rest_split.png", layers)
print("wrote", fd / "diag" / "rest_split.png", "(side view, left->right: both, scales, betas, template)")
