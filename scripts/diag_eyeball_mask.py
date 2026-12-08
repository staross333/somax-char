"""Draw scan_eyeball_faces over the scan's texture, cropped to the eyes.

    python diag_eyeball_mask.py <fit_dir> <scan.glb> [--out png] [--thr 0.3] [--grow 0]
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import trimesh
from pygltflib import GLTF2

from eye_regions import eye_frames, scan_eyeball_faces

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("fit_dir")
ap.add_argument("scan")
ap.add_argument("--out", default=str(ROOT / "out" / "diag_eyeball_mask.png"))
ap.add_argument("--thr", type=float, default=0.3)
ap.add_argument("--grow", type=int, default=0)
a = ap.parse_args()
fd = Path(a.fit_dir)
pkg = np.load(fd / "package.npz")
params = np.load(fd / "params.npz")
verts = pkg["posed_mid"].astype(np.float64)
fvi, fvc = pkg["mid_fvi"], pkg["mid_fvc"]
start = np.concatenate([[0], np.cumsum(fvc)[:-1]])
tris = np.array([(fvi[s], fvi[s + k], fvi[s + k + 1]) for s, c in zip(start, fvc) for k in range(1, c - 1)])
bags = np.load(ROOT / "ext" / "SOMA-X" / "assets" / "SOMA_neutral.npz")["segment_eye_bags"]

scan = trimesh.load(a.scan, force="mesh", process=False)
sv = np.asarray(scan.vertices, np.float64) * float(params["scan_scale"])
sf = np.asarray(scan.faces, np.int64)
suv = np.asarray(scan.visual.uv, np.float64)
_, weld = np.unique(np.round(sv / 1e-6).astype(np.int64), axis=0, return_inverse=True)
weld = weld.reshape(-1)
_, wv_idx = np.unique(weld, return_index=True)
mask = scan_eyeball_faces(sv[wv_idx], weld[sf], eye_frames(verts, tris, bags), thr=a.thr, grow=a.grow)
print(f"{int(mask.sum())} eyeball faces")

g = GLTF2().load(a.scan)
ti = g.materials[0].pbrMetallicRoughness.baseColorTexture.index
bv = g.bufferViews[g.images[g.textures[ti].source].bufferView]
blob = g.binary_blob()[bv.byteOffset or 0:(bv.byteOffset or 0) + bv.byteLength]
img = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
H, W = img.shape[:2]
over = img.copy()
px = np.stack([(suv[:, 0] % 1) * W, (1 - suv[:, 1] % 1) * H], 1)
for f in sf[mask]:
    cv2.fillPoly(over, [np.round(px[f] * 4).astype(np.int32)], (255, 0, 255), shift=2)
vis = cv2.addWeighted(img, 0.5, over, 0.5, 0)
rows = []
for side in (1, -1):  # one crop per eye (the atlas puts them far apart)
    fs = sf[mask & (sv[sf].mean(1)[:, 0] * side > 0)]
    if not len(fs):
        continue
    pts = px[np.unique(fs)]
    ctr = pts.mean(0).astype(int)
    x0, y0 = (ctr - 90).clip(0)
    crop = lambda im: cv2.resize(im[y0:y0 + 180, x0:x0 + 180], (540, 540), interpolation=cv2.INTER_NEAREST)
    rows.append(np.hstack([crop(img), crop(vis)]))
cv2.imwrite(a.out, np.vstack(rows))
print(a.out)
