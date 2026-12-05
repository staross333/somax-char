"""Read MHR head coefficients from a front picture and a profile picture with frommhr.

    python face_reader.py front.png profile.png out.json [--work DIR]

Uses ext/frommhr/predict.py's functions; the only addition is that the pictures may be full-body
shots: the head is cropped first (OpenCV's Haar face detectors) so MediaPipe's Face Landmarker can
find the eyes. A profile looking to the picture's right is mirrored, as in predict.py.
Runs on the CPU (~10 s). Errors exit non-zero with the reason on stderr.
"""
import argparse
import importlib.util
import json
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
FROMMHR = ROOT / "ext" / "frommhr"
PACKAGE = FROMMHR / "frommhr.safetensors"


def load_predict():
    spec = importlib.util.spec_from_file_location("frommhr_predict", FROMMHR / "predict.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def flatten_backdrop(rgb8, border=20):
    """Even out a backdrop's light gradient (photos; the reader's plain-backdrop test assumes flat
    renders): per channel, a quadratic in x, y fitted to the top and side borders (upper 70%, the
    body is below) with outliers rejected, then the picture divided by it."""
    H, W = rgb8.shape[:2]
    rgb = rgb8.astype(np.float32)
    ys, xs = np.mgrid[0:H, 0:W]
    m = np.zeros((H, W), bool)
    m[:border] = True
    m[: int(0.7 * H), :border] = True
    m[: int(0.7 * H), -border:] = True
    x, y = xs[m] / W - 0.5, ys[m] / H - 0.5
    X = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], 1)
    gx, gy = xs / W - 0.5, ys / H - 0.5
    G = np.stack([np.ones_like(gx), gx, gy, gx * gx, gx * gy, gy * gy], -1)
    out = np.empty_like(rgb)
    for c in range(3):
        v = rgb[..., c][m]
        keep = np.ones(len(v), bool)
        for _ in range(3):  # drop border pixels that are the figure, not the backdrop
            coef = np.linalg.lstsq(X[keep], v[keep], rcond=None)[0]
            r = v - X @ coef
            mad = np.median(np.abs(r[keep])) + 1e-3
            keep = np.abs(r) < 4 * mad
        field = np.clip(G @ coef, 8, None)
        out[..., c] = rgb[..., c] * (np.median(v[keep]) / field)
    return np.clip(out, 0, 255).astype(np.uint8)


def clean_edges(rgb8, n=6):
    """Replace the outermost n pixels with the ones just inside. Generated and re-saved pictures often have
    stray pixels on their very edge, and a single one in the top row reads as "the head is cut off". A head
    that really leaves the picture still reaches the inner pixels."""
    return np.pad(rgb8[n:-n, n:-n], ((n, n), (n, n), (0, 0)), mode="edge")


def head_crop(rgb8, profile=False):
    """Square crop around the largest face (3.2 face widths), upscaled to 768 px; the picture
    unchanged when no face is found or the face is already large."""
    g = cv2.cvtColor(rgb8, cv2.COLOR_RGB2GRAY)
    H, W = g.shape
    name = "haarcascade_profileface.xml" if profile else "haarcascade_frontalface_default.xml"
    cc = cv2.CascadeClassifier(cv2.data.haarcascades + name)
    faces = [tuple(r) for r in cc.detectMultiScale(g, 1.1, 5, minSize=(24, 24))]
    if profile:  # the profile detector finds one facing direction: also try the mirror image
        faces += [(W - x - w, y, w, h) for x, y, w, h in cc.detectMultiScale(g[:, ::-1].copy(), 1.1, 5, minSize=(24, 24))]
    if len(faces) == 0:
        return rgb8, None
    x, y, w, h = (int(v) for v in max(faces, key=lambda r: r[2] * r[3]))
    if w > 0.3 * min(H, W):  # already a head shot
        return rgb8, None
    cx, cy, s = x + w / 2, y + 0.4 * h, 3.2 * w
    x0, y0 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
    x1, y1 = int(min(W, cx + s / 2)), int(min(H, cy + s / 2))
    crop = rgb8[y0:y1, x0:x1]
    k = 768 / crop.shape[0]
    return cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC), (x0, y0, x1, y1)


def find_eye_line(P, rgb8, landmarker):
    """P.eye_line, retried on padded and mirrored copies when MediaPipe misses the face. Its detector can
    miss a head that fills the picture or touches an edge (a close profile); with a margin of backdrop
    around it, the same face is found. The result is mapped back to rgb8's pixels."""
    try:
        return P.eye_line(rgb8, landmarker)
    except SystemExit as first:
        H, W = rgb8.shape[:2]
        for k in (0.15, 0.3, 0.5):
            p = int(k * max(H, W))
            padded = np.pad(rgb8, ((p, p), (p, p), (0, 0)), mode="edge")
            for mirror in (False, True):
                try:
                    eye_y, right = P.eye_line(padded[:, ::-1] if mirror else padded, landmarker)
                except SystemExit:
                    continue
                print(f"  face found with a {k:.0%} margin{' (mirrored)' if mirror else ''}")
                return eye_y - p, right != mirror
        raise first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("front")
    ap.add_argument("profile", help="the left profile (one looking to the picture's right is mirrored)")
    ap.add_argument("out")
    ap.add_argument("--work", type=Path, help="write the front crop here (for inspection)")
    a = ap.parse_args()
    P = load_predict()
    torch.set_grad_enabled(False)

    landmarker = P.CACHE / "face_landmarker.task"
    if not landmarker.is_file():  # same download as predict.py
        P.CACHE.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(P.LANDMARKER_URL, landmarker.with_suffix(".part"))
        landmarker.with_suffix(".part").replace(landmarker)

    package = P.load_package(PACKAGE)
    config = package["config"]
    network = P.Network(config).eval()
    network.load_state_dict(package["weights"])

    views, crops = [], {}
    for name, path in (("front", a.front), ("left", a.profile)):
        rgb8, box = head_crop(P.open_picture(path), profile=name == "left")
        rgb8 = flatten_backdrop(clean_edges(rgb8))
        if a.work:
            cv2.imwrite(str(a.work / f"face_{name}_crop.png"), cv2.cvtColor(rgb8, cv2.COLOR_RGB2BGR))
        try:
            eye_y, right = find_eye_line(P, rgb8, landmarker)
        except SystemExit as e:
            raise SystemExit(f"{name} picture: {e}") from None
        mirrored = name == "left" and right  # the reader saw left profiles only
        rgb = (rgb8[:, ::-1] if mirrored else rgb8).astype(np.float32) / 255
        try:
            frame = P.framing(rgb, eye_y)
        except SystemExit as e:
            raise SystemExit(f"{name} picture: {e}") from None
        views.append(torch.stack([P.crop(rgb, frame, network.size, j) for j in P.JITTERS]))
        crops[name] = {"crown_px": frame[0], "eyes_px": round(frame[1], 1), "head_px": round(frame[2], 1),
                       "middle_px": frame[3], "mirrored": bool(mirrored), "head_box": box}
    out = network(torch.stack(views, 1)).mean(0)
    k = config["coefficients"]
    sliders = torch.sigmoid(out[k:])
    result = {
        "mhr_head": [round(float(v), 4) for v in out[:k]],
        "pigments": {n: round(v, 5) for n, v in P.slider_values([float(v) for v in sliders], config["sliders"]).items()},
        "crops_px": crops,
    }
    Path(a.out).write_text(json.dumps(result, indent=1))
    print("mhr_head", result["mhr_head"])


if __name__ == "__main__":
    main()
