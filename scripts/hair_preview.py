"""Check a hair placement without the browser: renders the body with the hair from front / side / back.
usage: hair_preview.py <fit/package.npz> <hair name> <out.png> [nopush]"""
import json
import struct
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from pathlib import Path

from soma.assets import get_assets_dir

import hair

pkg_path, name, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
tri = np.load(Path(get_assets_dir()) / "SOMA_neutral.npz")["triangles"]
blob = hair.build(name, pkg_path, tri, collide="nopush" not in sys.argv)
n = struct.unpack_from("<I", blob)[0]
head = json.loads(blob[4:4 + n])
nv, nf = head["verts"], head["tris"]
off = 4 + n
pos = np.frombuffer(blob, "<f4", nv * 3, off).reshape(-1, 3)
off += nv * 12
col = np.frombuffer(blob, "<f4", nv * 3, off).reshape(-1, 3)
off += nv * 12
htri = np.frombuffer(blob, "<u4", nf * 3, off).reshape(-1, 3)
print(json.dumps(head["fit"]), "cards", head["cards"], "on chains", head["cards_on_chain"], "chains", len(head["chains"]),
      "stiffness:", head["stiffness_source"], "colliders", len(head["colliders"]))
print("collider radii", sorted({(head["joints"][c["joint"]], round(c["r"], 3)) for c in head["colliders"]}))

body = np.load(pkg_path)["mid_verts"]
srgb = np.clip(col, 0, 1) ** (1 / 2.2)


def draw(ax, yaw, title):
    a = np.radians(yaw)
    R = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    polys, colors, depth = [], [], []
    for V, T, C in ((body, tri, None), (pos, htri, srgb)):
        P = V @ R.T
        t = P[T]
        nrm = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
        light = 0.35 + 0.65 * np.abs(nrm @ np.array([0.3, 0.45, 0.84]))
        base = np.tile([0.85, 0.72, 0.63], (len(T), 1)) if C is None else C[T].mean(1)
        keep = t[:, :, 1].max(1) > 1.12
        polys.append(t[keep][:, :, :2])
        colors.append(np.clip(base * light[:, None], 0, 1)[keep])
        depth.append(t[keep][:, :, 2].mean(1))
    polys, colors, depth = map(np.concatenate, (polys, colors, depth))
    order = np.argsort(depth)
    ax.add_collection(PolyCollection(polys[order], facecolors=colors[order], edgecolors=colors[order], linewidths=0.2))
    ax.set_xlim(-0.27, 0.27)
    ax.set_ylim(1.17, 1.76)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title)


fig, axes = plt.subplots(1, 4, figsize=(20, 6.2))
for ax, (yaw, title) in zip(axes, ((0, "front"), (35, "3/4"), (90, "side"), (180, "back"))):
    draw(ax, yaw, title)
plt.tight_layout()
plt.savefig(out, dpi=85)
