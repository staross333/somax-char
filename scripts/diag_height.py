"""How much does the size a scan is fitted at change the result? Fits scans at several sizes (x FIT_HEIGHT; the
Height setting itself only scales the result) and compares them at 1.70 m:
surface error before/after the detail stage, how far the head's top is above the scan's, and where the joints land.

usage: python scripts/diag_height.py outdir sizes scan.glb [scan.glb ...]      (sizes: 0.9,1,1.1)
"""
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh

sys.path.insert(0, str(Path(__file__).parent))
from fit_common import DEV, SomaFit  # noqa: E402
from fit_scan import FIT_HEIGHT, run_fit  # noqa: E402
from gpu_query import SurfaceQuery  # noqa: E402

REF = 1.70
JOINTS = ["Hips", "Chest", "Neck1", "Head", "LeftArm", "LeftForeArm", "LeftHand", "RightArm", "RightForeArm",
          "RightHand", "LeftLeg", "LeftShin", "LeftFoot", "RightLeg", "RightShin", "RightFoot"]


def two_sided(scan_q, samples, v, faces):
    """Mean model->scan and scan->model distances."""
    used = torch.unique(faces)
    cp = scan_q.closest(v[used])[0]
    cp2 = SurfaceQuery(v, faces).closest(samples)[0]
    return (v[used] - cp).norm(dim=1).mean().item(), (samples - cp2).norm(dim=1).mean().item()


def evaluate(out, height):
    sc = np.load(next(Path(out).glob("scanprep_*.npz")))
    ck = np.load(out / "coarse.npz")
    size = float(ck["size"])
    fit = SomaFit(lods=("mid",))
    with torch.no_grad():
        for k in ("betas", "scales", "log_gs", "pose", "transl"):
            getattr(fit, k).copy_(torch.from_numpy(ck[k]).to(DEV))
        fit.cache_identity("mid")
        v, _ = fit.posed(identity="cached")
        v = v / size * height / FIT_HEIGHT
    samples = torch.from_numpy(sc["samples"] * np.float32(height / FIT_HEIGHT)).to(DEV)
    scan_q = SurfaceQuery(sc["verts"] * np.float32(height / FIT_HEIGHT), sc["faces"])
    faces = fit.faces[fit.data_mask[fit.faces].all(1)]
    final = trimesh.load(out / "fit_posed.obj", process=False)
    vf = torch.from_numpy(np.asarray(final.vertices, np.float32)).to(DEV)
    k = REF / height
    jw = fit.joint_world("mid")[:, :3, 3] * REF / (FIT_HEIGHT * size)
    names = list(fit.layer.public_joint_names)
    return dict(size=size, coarse=[d * k * 1000 for d in two_sided(scan_q, samples, v, faces)],
                final=[d * k * 1000 for d in two_sided(scan_q, samples, vf, faces)],
                top=float(vf[:, 1].max() - samples[:, 1].max()) * k * 1000, gs=float(np.exp(ck["log_gs"][0])), betas=float(np.linalg.norm(ck["betas"])),
                scales=float(np.linalg.norm(ck["scales"] - 1)),
                joints=np.array([jw[names.index(j)] for j in JOINTS]).tolist())


def main():
    root, sizes = Path(sys.argv[1]), [float(h) for h in sys.argv[2].split(",")]
    fit = SomaFit(lods=("mid",))
    with torch.no_grad():
        v, _ = fit.posed()
    print(f"SOMA's own height: {float(v[:, 1].max() - v[:, 1].min()):.3f} m", flush=True)
    for scan in sys.argv[3:]:
        rows = []
        for f in sizes:
            out = root / Path(scan).stem / f"{f:.2f}"
            with contextlib.redirect_stdout(io.StringIO()):
                run_fit(scan, out, height=REF, size=f)
                rows.append(evaluate(out, REF))
        J = np.array([r["joints"] for r in rows])
        off = np.linalg.norm(J - np.median(J, 0), axis=2) * 1000  # (sizes, joints) mm from the median
        print(f"\n{Path(scan).stem}   (mm at {REF} m; fit/cover)")
        for r, o in zip(rows, off):
            worst = int(o.argmax())
            print(f"  {r['size']:.2f}x  coarse {r['coarse'][0]:5.1f}/{r['coarse'][1]:5.1f}"
                  f"  final {r['final'][0]:5.2f}/{r['final'][1]:5.2f}  top {r['top']:+4.0f}  joints {o.mean():5.1f} (max {o.max():5.1f} "
                  f"{JOINTS[worst]})  gs {r['gs']:.3f} |b| {r['betas']:.1f} |s| {r['scales']:.2f}", flush=True)
        (root / Path(scan).stem / "rows.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
