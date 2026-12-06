"""Skin colour matching between the head projected from the face pictures and the body baked from the scan.

bake_texture.py (with --face) writes, next to albedo.png:
  albedo_raw.png   the albedo before matching
  skin_region.png  R: how much of each texel came from the pictures (0 = scan body, 1 = photo face), G: on the mesh

analyse() measures one skin colour per region, in CIELAB: the median of the texels that fall in a Gaussian
ellipse in the a*b* plane, found iteratively from a loose skin-hue prior. Clothes, hair, brows, lips and eye
fill mostly fall outside it.

apply() moves every texel toward a target skin colour:
  source  = lerp(body, face, region)              (the skin colour the texel's region was measured to have)
  weight  = lerp(w_body, w_face, region) * chroma ramp
            w_r = 1 inside `tol` sigma of region r's a*b* ellipse, Gaussian fall-off outside (1 sigma wide)
            chroma ramp: 0 below C* 4, 1 above C* 10 (greys have no meaningful hue)
  even out (optional): Lab -= even * weight * (local skin mean - source)
            local skin mean = weight-normalised blur (3 box passes, radius 1% of the atlas): removes the
            large-scale tone patches the photo lighting leaves on the face, keeps pores, freckles, shading detail
  L*      += weight * (L* * target.L / source.L - L*)   (ratio: keeps shading and detail)
  a*, b*  += weight * (target.ab - source.ab)
Target: {"mode": "blend", "t": 0..1} = lerp(body, face, t) in Lab, or {"mode": "custom", "lab": [L, a, b]};
plus optional "tol" (mask tolerance in sigma, default 2) and "even" (0..1, default 0).

The web page (index.html, "Match skin") repeats the mask and the shift in JS for its live preview; keep the two
in step.
"""
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

_M = np.array([[0.4124564, 0.3575761, 0.1804375],
               [0.2126729, 0.7151522, 0.0721750],
               [0.0193339, 0.1191920, 0.9503041]], np.float32)
_WHITE = np.array([0.95047, 1.0, 1.08883], np.float32)
_EPS, _KAPPA = 216 / 24389, 24389 / 27
CORE_SIGMA = 2.0  # default tol: mask is 1 inside this many standard deviations of the region's skin ellipse
TOL_RANGE = (0.5, 6.0)
EVEN_RADIUS = 0.01  # even-out blur: box radius as a fraction of the atlas width (3 passes ~ Gaussian)


def srgb_to_lab(rgb):
    """rgb in 0..1 (..., 3) -> CIELAB (D65)."""
    rgb = rgb.astype(np.float32)
    c = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = c @ _M.T / _WHITE
    f = np.where(xyz > _EPS, np.cbrt(xyz), (_KAPPA * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def lab_to_srgb(lab):
    fy = (lab[..., 0] + 16) / 116
    f = np.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], -1)
    f3 = f ** 3
    xyz = np.where(f3 > _EPS, f3, (116 * f - 16) / _KAPPA) * _WHITE
    c = np.clip(xyz @ np.linalg.inv(_M).T.astype(np.float32), 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def _read(fit_dir):
    fd = Path(fit_dir)
    raw = cv2.imread(str(fd / "albedo_raw.png"), cv2.IMREAD_COLOR)[..., ::-1]
    reg = cv2.imread(str(fd / "skin_region.png"), cv2.IMREAD_COLOR)
    return raw, reg[..., 2].astype(np.float32) / 255, reg[..., 1] > 127


def available(fit_dir):
    """Inputs written by a face bake of the current fit (a later fit makes them stale)."""
    fd = Path(fit_dir)
    try:
        t = min((fd / "albedo_raw.png").stat().st_mtime_ns, (fd / "skin_region.png").stat().st_mtime_ns)
        return t >= (fd / "package.npz").stat().st_mtime_ns
    except OSError:
        return False


def _cluster(lab):
    """Skin colour of one region: Lab median of the texels in its a*b* ellipse (mean, covariance)."""
    rng = np.random.default_rng(0)
    if len(lab) > 300_000:
        lab = lab[rng.choice(len(lab), 300_000, replace=False)]
    L, a, b = lab[:, 0], lab[:, 1], lab[:, 2]
    C, h = np.hypot(a, b), np.degrees(np.arctan2(b, a))
    cand = lab[(C > 8) & (h > 10) & (h < 90) & (L > 15) & (L < 97)]  # loose skin prior (pink .. olive)
    if len(cand) < 200:
        return None
    ab = cand[:, 1:].astype(np.float64)
    inl = np.ones(len(ab), bool)
    for _ in range(5):
        m = np.median(ab[inl], 0)
        S = np.cov((ab[inl] - m).T) + np.eye(2) * 1.0
        d = (ab - m) @ np.linalg.inv(S)
        new = np.sqrt((d * (ab - m)).sum(1)) < 2.5
        if new.sum() < 100 or (new == inl).all():
            break
        inl = new
    S = np.cov((ab[inl] - ab[inl].mean(0)).T) + np.eye(2) * 4.0  # floor: 2 units of std
    return dict(lab=np.median(cand[inl], 0).astype(np.float64).round(2).tolist(), ab_mean=ab[inl].mean(0).round(3).tolist(),
                ab_cov=S.round(4).tolist(), ab_icov=np.linalg.inv(S).round(6).tolist(),
                texels=int(inl.sum()), share=round(float(inl.mean()), 3))


def analyse(fit_dir):
    """{"face": cluster, "body": cluster}, cached in skin_stats.json while the inputs are unchanged."""
    fd = Path(fit_dir)
    out = fd / "skin_stats.json"
    if out.exists() and out.stat().st_mtime_ns >= (fd / "skin_region.png").stat().st_mtime_ns:
        return json.loads(out.read_text())
    raw, a, on = _read(fd)
    lab = srgb_to_lab(raw.reshape(-1, 3).astype(np.float32) / 255)
    a, on = a.reshape(-1), on.reshape(-1)
    st = dict(face=_cluster(lab[on & (a > 0.9)]), body=_cluster(lab[on & (a < 0.02)]))
    if st["face"] is None or st["body"] is None:
        raise RuntimeError("not enough skin-coloured texels on the " + ("face" if st["face"] is None else "body"))
    out.write_text(json.dumps(st, indent=1))
    return st


def target_lab(st, params):
    if params.get("mode") == "custom":
        return np.asarray(params["lab"], np.float32)
    t = float(np.clip(params.get("t", 0.5), 0, 1))
    return (1 - t) * np.asarray(st["body"]["lab"], np.float32) + t * np.asarray(st["face"]["lab"], np.float32)


def _ellipse_weight(ab, c, tol=CORE_SIGMA):
    d = ab - np.asarray(c["ab_mean"], np.float32)
    d2 = (d @ np.asarray(c["ab_icov"], np.float32) * d).sum(-1)
    return np.exp(-0.5 * np.maximum(np.sqrt(d2) - tol, 0) ** 2)


def tolerance(params):
    return float(np.clip((params or {}).get("tol", CORE_SIGMA), *TOL_RANGE))


def weights(lab, a, st, tol=CORE_SIGMA):
    """(H,W) skin mask: lerp of the two regions' ellipse weights, times the chroma ramp."""
    ab = lab[..., 1:]
    w = (1 - a) * _ellipse_weight(ab, st["body"], tol) + a * _ellipse_weight(ab, st["face"], tol)
    return w * np.clip((np.hypot(ab[..., 0], ab[..., 1]) - 4) / 6, 0, 1)


def local_mean(lab, w):
    """Weight-normalised local mean of `lab` over skin texels (3 replicate-border box passes)."""
    r = max(1, round(lab.shape[1] * EVEN_RADIUS))
    acc = np.concatenate([lab * w[..., None], w[..., None]], -1).astype(np.float32)
    for _ in range(3):
        acc = cv2.blur(acc, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REPLICATE)
    return acc[..., :3] / np.maximum(acc[..., 3:], 1e-4)


def apply(fit_dir, params):
    """Write albedo.png from albedo_raw.png: matched with `params`, or unchanged when params is None."""
    fd = Path(fit_dir)
    if not params:
        shutil.copyfile(fd / "albedo_raw.png", fd / "albedo.png")
        return None
    st = analyse(fd)
    raw, a, _ = _read(fd)
    lab = srgb_to_lab(raw.astype(np.float32) / 255)
    face, body = np.asarray(st["face"]["lab"], np.float32), np.asarray(st["body"]["lab"], np.float32)
    tgt = target_lab(st, params)
    src = (1 - a[..., None]) * body + a[..., None] * face
    w = weights(lab, a, st, tolerance(params))
    even = float(np.clip(params.get("even", 0.0), 0, 1))
    if even > 0:
        lab = lab - (even * w)[..., None] * (local_mean(lab, w) - src)
    w = w[..., None]
    out = lab.copy()
    out[..., :1] += w * (lab[..., :1] * (tgt[0] / np.maximum(src[..., :1], 1)) - lab[..., :1])
    out[..., 1:] += w * (tgt[1:] - src[..., 1:])
    out[..., 0] = np.clip(out[..., 0], 0, 100)
    rgb = (lab_to_srgb(out) * 255).round().clip(0, 255).astype(np.uint8)
    cv2.imwrite(str(fd / "albedo.png"), rgb[..., ::-1])
    return [round(float(x), 1) for x in tgt]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fit_dir")
    ap.add_argument("--t", type=float, help="blend: 0 = body colour, 1 = face colour")
    ap.add_argument("--lab", type=float, nargs=3, help="custom target L a b")
    ap.add_argument("--tol", type=float, default=CORE_SIGMA, help="mask tolerance (sigma of the skin ellipse)")
    ap.add_argument("--even", type=float, default=0.0, help="even out large-scale tone patches, 0..1")
    ap.add_argument("--reset", action="store_true", help="write the unmatched albedo back")
    args = ap.parse_args()
    print(json.dumps(analyse(args.fit_dir), indent=1))
    if args.reset:
        apply(args.fit_dir, None)
    elif args.lab or args.t is not None:
        p = {"mode": "custom", "lab": args.lab} if args.lab else {"mode": "blend", "t": args.t}
        print("target", apply(args.fit_dir, {**p, "tol": args.tol, "even": args.even}))
