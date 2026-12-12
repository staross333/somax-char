"""Which source mesh gives the cleaner rebind rest (display A-pose)? usage: python scripts/diag_rebind_source.py jobs/<id>
  a) LBS of the SOMA-bind rest (mid_verts) by the display pose
  b) LBS of the fit in the scan pose (posed_mid) by scan pose -> display pose
Reports whether posed_mid is the LBS of mid_verts by the scan pose, and edge-length distortion vs posed_mid
(the surface that matches the scan) per region."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import display_pose as dp  # noqa: E402

fd = Path(sys.argv[1]) / "fit"
pkg = np.load(fd / "package.npz")
names = [str(n) for n in pkg["joint_names"]]
V = pkg["mid_verts"].astype(np.float64)
P = pkg["posed_mid"].astype(np.float64)
W = pkg["mid_weights"].astype(np.float64)
bw, par, _, corr = dp.load_for_package(fd / "package.npz")
S = np.load(fd / dp.SCAN_WORLD_FILE)
A = dp.pose_world(bw, par, names, corr, 1.0)


def lbs(X, M):
    Xh = np.c_[X, np.ones(len(X))]
    return np.einsum("vj,jab,vb->va", W, M[:, :3, :], Xh)


Pl = lbs(V, S @ np.linalg.inv(bw))
d = np.linalg.norm(Pl - P, axis=1)
print(f"posed_mid vs LBS(mid_verts, scan pose): mean {d.mean()*1000:.2f} mm, max {d.max()*1000:.2f} mm")

Ra = lbs(V, A @ np.linalg.inv(bw))
Rb = lbs(P, A @ np.linalg.inv(S))
fvi, fvc = pkg["mid_fvi"], pkg["mid_fvc"]
st = np.r_[0, np.cumsum(fvc)[:-1]]
E = set()
for s, c in zip(st, fvc):
    f = fvi[s:s + c]
    for k in range(c):
        a, b = int(f[k]), int(f[(k + 1) % c])
        E.add((min(a, b), max(a, b)))
E = np.array(sorted(E))


def elen(X):
    return np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1)


ref = elen(P)
dom = W.argmax(1)
regions = {"arms": ("Arm", "ForeArm", "Shoulder"), "hands": ("Hand", "Thumb", "Index", "Middle", "Ring", "Pinky"),
           "torso": ("Spine", "Chest", "Hips"), "neck/head": ("Neck", "Head", "Jaw", "Eye"),
           "legs": ("Leg", "Shin", "Foot", "Toe")}
for lab, X in (("a) from SOMA bind", Ra), ("b) from scan pose", Rb), ("SOMA bind rest itself", V)):
    r = np.abs(elen(X) / ref - 1)
    parts = []
    for rn, keys in regions.items():
        m = np.array([any(k in names[dom[e[0]]] for k in keys) for e in E])
        parts.append(f"{rn} {r[m].mean()*100:.2f}%/{np.percentile(r[m], 99)*100:.1f}%")
    print(f"{lab:24s} edge strain vs scan-pose fit, mean/p99: " + "  ".join(parts))
print(f"a vs b: mean {np.linalg.norm(Ra - Rb, axis=1).mean()*1000:.2f} mm, max {np.linalg.norm(Ra - Rb, axis=1).max()*1000:.1f} mm")
