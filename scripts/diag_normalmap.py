"""Where does the tangent-space normal map tilt far from the mesh normal? (artifact hunting)

    .venv/Scripts/python scripts/diag_normalmap.py jobs/<id>/export/Character_normal.png
writes out/nmap_tilt.png: black = flat, red > 45 deg, yellow > 70 deg; prints a histogram.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

p = Path(sys.argv[1])
img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float32)
img /= 65535.0 if img.max() > 255 else 255.0
n = img[..., :3] * 2 - 1
z = n[..., 2] / (np.linalg.norm(n, axis=-1) + 1e-9)
ang = np.degrees(np.arccos(np.clip(z, -1, 1)))
covered = np.abs(img[..., :3] - 0.5).sum(-1) > 1e-3  # padding is usually flat (0.5,0.5,1) or 0
a = ang[covered]
for t in (15, 30, 45, 60, 70, 80, 90):
    print(f"> {t:3d} deg: {np.mean(a > t) * 100:6.3f} %")
vis = np.zeros(ang.shape + (3,), np.uint8)
vis[..., 2] = np.clip(ang / 45 * 120, 0, 120).astype(np.uint8)
vis[ang > 45] = (0, 0, 255)
vis[ang > 70] = (0, 255, 255)
out = Path(__file__).resolve().parent.parent / "out" / "nmap_tilt.png"
cv2.imwrite(str(out), vis)
print("wrote", out)
