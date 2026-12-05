"""montage.py out.png row1a.png,row1b.png,... row2a.png,...  (each arg = one row, comma separated)"""
import sys

import cv2
import numpy as np

rows = []
for arg in sys.argv[2:]:
    ims = [cv2.imread(p) for p in arg.split(",")]
    h = min(i.shape[0] for i in ims)
    rows.append(np.hstack([cv2.resize(i, (int(i.shape[1] * h / i.shape[0]), h)) for i in ims]))
w = min(r.shape[1] for r in rows)
cv2.imwrite(sys.argv[1], np.vstack([cv2.resize(r, (w, int(r.shape[0] * w / r.shape[1]))) for r in rows]))
