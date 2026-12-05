"""Eyeballs for the export: SOMA-X's template eye meshes placed in the fitted eye sockets.

    python eyes.py <fit_dir> [--face face.json]   -> <fit_dir>/eyes.npz

The template rig (SOMA_template_rig.usda) has eye meshes the fit never touches. Each side's eyeball
(choroid) is moved into the fitted rest mesh by the similarity (scale, rotation, translation) that
maps the template's eye-socket vertices onto the fitted ones (same vertex ids: the skin is SOMA's mid
mesh in both). Colours are per vertex: sclera, an iris (frommhr's iris pigments through its colour
table when a face reading is given, else brown) and a pupil, around the eye's forward axis (+Z).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom

ROOT = Path(__file__).resolve().parent.parent
RIG = ROOT / "ext" / "SOMA-X" / "assets" / "SOMA_template_rig.usda"
NEUTRAL = ROOT / "ext" / "SOMA-X" / "assets" / "SOMA_neutral.npz"
FROMMHR = ROOT / "ext" / "frommhr" / "frommhr.safetensors"
SCLERA = np.array([0.62, 0.56, 0.52])  # linear RGB, frommhr's neutral sclera
PUPIL = np.array([0.01, 0.01, 0.01])
BROWN = np.array([0.06, 0.03, 0.015])


def similarity(a, b):
    """s, R, t minimising |s R a + t - b|^2 (Umeyama)."""
    ma, mb = a.mean(0), b.mean(0)
    A, B = a - ma, b - mb
    U, S, Vt = np.linalg.svd(B.T @ A)
    d = np.array([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ np.diag(d) @ Vt
    s = (S * d).sum() / (A ** 2).sum()
    return s, R, mb - s * R @ ma


def iris_colour(face_json):
    """Linear RGB from frommhr's iris table (axes: pheomelanin linear, eumelanin log-spaced)."""
    if not face_json or not Path(face_json).exists():
        return BROWN
    from safetensors import safe_open
    with safe_open(str(FROMMHR), framework="np") as f:
        table = f.get_tensor("colour.iris_table")  # (3, pheo, eu)
        axes = json.loads(f.metadata()["package"])["colour"]["axes"]
    pg = json.loads(Path(face_json).read_text())["pigments"]
    e0, e1, ne = axes["iris_eu"]
    p0, p1, npg = axes["iris_pheo"]
    ie = np.log(max(pg["iris_eu"], e0) / e0) / np.log(e1 / e0) * (ne - 1)
    ip = (pg["iris_pheo"] - p0) / (p1 - p0) * (npg - 1)
    ie, ip = np.clip(ie, 0, ne - 1.001), np.clip(ip, 0, npg - 1.001)
    i0, j0 = int(ip), int(ie)
    fi, fj = ip - i0, ie - j0
    t = table
    return ((t[:, i0, j0] * (1 - fj) + t[:, i0, j0 + 1] * fj) * (1 - fi)
            + (t[:, i0 + 1, j0] * (1 - fj) + t[:, i0 + 1, j0 + 1] * fj) * fi)


def inner_wall(v, fvi, fvc, c):
    """Vertices whose (area-weighted) normal points towards the centre c."""
    starts = np.concatenate([[0], np.cumsum(fvc)[:-1]])
    n = np.zeros_like(v)
    for s, k in zip(starts, fvc):
        f = fvi[s:s + k]
        fn = sum(np.cross(v[f[i]] - v[f[0]], v[f[i + 1]] - v[f[0]]) for i in range(1, k - 1))
        n[f] += fn
    return (n * (v - c)).sum(1) < 0


def mesh(stage, name):
    m = UsdGeom.Mesh(next(p for p in stage.Traverse() if p.GetName() == name))
    return (np.array(m.GetPointsAttr().Get(), np.float64), np.array(m.GetFaceVertexIndicesAttr().Get(), np.int32),
            np.array(m.GetFaceVertexCountsAttr().Get(), np.int32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fit_dir")
    ap.add_argument("--face", help="face_reader.py's face.json: iris colour from its pigments")
    a = ap.parse_args()
    fd = Path(a.fit_dir)
    rest = np.load(fd / "package.npz")["mid_verts"].astype(np.float64)
    stage = Usd.Stage.Open(str(RIG))
    tmpl, _, _ = mesh(stage, "c_skin_mid")
    if len(tmpl) != len(rest):
        raise SystemExit(f"template skin has {len(tmpl)} vertices, the fit {len(rest)}")
    bags = np.load(NEUTRAL)["segment_eye_bags"]
    iris = iris_colour(a.face)
    out = {}
    for side, pre, sign in (("Left", "l", 1), ("Right", "r", -1)):  # the person's left is +x
        ids = bags[tmpl[bags, 0] * sign > 0]
        s, R, t = similarity(tmpl[ids], rest[ids])
        resid = np.linalg.norm(tmpl[ids] @ R.T * s + t - rest[ids], axis=1)
        v, fvi, fvc = mesh(stage, f"{pre}_choroid_hi")
        v_t = v @ R.T * s + t
        # colour around the eye's forward axis: the template eye looks along +z, carried by R
        c = (v.min(0) + v.max(0)) / 2
        d = v - c
        ang = np.degrees(np.arccos(np.clip(d[:, 2] / (np.linalg.norm(d, axis=1) + 1e-12), -1, 1)))
        k_iris = np.clip((30 - ang) / 3, 0, 1)[:, None]   # iris ~ 30 deg from the axis, soft limbus
        k_pupil = np.clip((11 - ang) / 2, 0, 1)[:, None]
        col = SCLERA * (1 - k_iris) + iris * k_iris
        col = col * (1 - k_pupil) + PUPIL * k_pupil
        # The choroid is a double-walled cup open at the pupil: through the opening one sees its inner wall,
        # which must be dark (coloured by angle it was sclera: a light disc in the pupil)
        col[inner_wall(v, fvi, fvc, c)] = PUPIL
        out.update({f"{side}_verts": v_t.astype(np.float32), f"{side}_fvi": fvi, f"{side}_fvc": fvc,
                    f"{side}_col": col.astype(np.float32)})
        print(f"{side} eye: scale {s:.4f}, socket fit {resid.mean()*1000:.2f} mm mean ({len(ids)} socket verts)")
    np.savez(fd / "eyes.npz", **out)
    print("iris colour (linear)", np.round(iris, 3), "->", fd / "eyes.npz")


if __name__ == "__main__":
    main()
