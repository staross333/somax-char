"""Show skin_match's mask and result on the head tile -> out/skinmask.png (raw | mask | matched), plus stats.

Works on a copy in out/skintest, so the job's albedo.png is left alone.
usage: python diag_skinmask.py <fit_dir> [--t 0.5] [--tol 2] [--even 0]
"""
import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np

import skin_match as sm

ap = argparse.ArgumentParser()
ap.add_argument("fit_dir")
ap.add_argument("--t", type=float, default=0.5)
ap.add_argument("--tol", type=float, default=sm.CORE_SIGMA)
ap.add_argument("--even", type=float, default=0.0)
args = ap.parse_args()

out_dir = Path(__file__).resolve().parent.parent / "out"
tmp = out_dir / "skintest"
tmp.mkdir(parents=True, exist_ok=True)
for f in ("albedo_raw.png", "skin_region.png", "skin_stats.json"):
    if (Path(args.fit_dir) / f).exists():
        shutil.copy2(Path(args.fit_dir) / f, tmp / f)  # copy2 keeps mtimes (skin_stats cache check)

st = sm.analyse(tmp)
raw, a, on = sm._read(tmp)
lab = sm.srgb_to_lab(raw.astype(np.float32) / 255)
w = sm.weights(lab, a, st, args.tol)
for name, m in (("face", on & (a > 0.9)), ("body", on & (a < 0.02))):
    print(f"{name}: w<0.5 {np.mean(w[m] < 0.5):.3f}  w<0.9 {np.mean(w[m] < 0.9):.3f}")
print("target", sm.apply(tmp, {"mode": "blend", "t": args.t, "tol": args.tol, "even": args.even}))

H = raw.shape[0] // 2  # head tile: top-left quarter of the atlas
alb = cv2.imread(str(tmp / "albedo.png"))[:H, :H]
m8 = cv2.cvtColor((w[:H, :H] * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
tile = np.concatenate([raw[:H, :H, ::-1], m8, alb], 1)
tile = cv2.resize(tile, (tile.shape[1] // 2, tile.shape[0] // 2), interpolation=cv2.INTER_AREA)
out = out_dir / "skinmask.png"
cv2.imwrite(str(out), tile)
print(out)
