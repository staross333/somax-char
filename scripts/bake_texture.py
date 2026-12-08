"""Bake textures in SOMA's UV layout (mid LOD 'st' set, packed into a 2x2 atlas).

scan  mode: for every texel, its point + smooth normal on the fitted (posed) mesh casts a ray
            inwards and outwards (cage +-ray_dist) against the OUTER scan surface only (the inner
            shells of double-layered scans are removed). The closest front-facing hit gives:
              albedo.png   scan texture, bilinear
              height.png   16-bit signed offset scan-vs-fit along the normal (0.5 grey = 0,
                           range +-height_range m, see maps.json)
              detail_bake.npz  per-texel hi-res normal in object space + triangle/barycentrics,
                           converted to a tangent-space normal map by blender_export.py (MikkTSpace)
            Rays that miss fall back to the closest outer surface point.
image mode: texel's 3D point projected into the front photo if it faces the camera;
            unseen texels take the colour of the nearest seen texel in 3D.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["scan", "image"])
ap.add_argument("fit_dir")
ap.add_argument("source", help="scan .glb or image")
ap.add_argument("--res", type=int, default=2048)
ap.add_argument("--ray_dist", type=float, default=0.03, help="max fit-to-scan distance searched (m)")
ap.add_argument("--height_range", type=float, default=0.02, help="height map range +- (m)")
ap.add_argument("--tilt_smooth", type=int, default=6, help="mesh smoothing passes for the regional normal-tilt check")
ap.add_argument("--steep_lo", type=float, default=0.2, help="regional share of >30 deg texels where detail starts fading")
ap.add_argument("--steep_hi", type=float, default=0.4, help="... and where it is gone")
ap.add_argument("--face", help="face_reader.py's face.json (its crops next to it): project the head's colour "
                               "from the front + profile pictures (scan mode)")
args = ap.parse_args()
fd = Path(args.fit_dir)
pkg = np.load(fd / "package.npz")
R = args.res

verts = pkg["posed_mid"].astype(np.float64)
fvi, fvc = pkg["mid_fvi"], pkg["mid_fvc"]
uv, uvidx = pkg["mid_uv"], pkg["mid_uvidx"]
assert len(uvidx) == len(fvi), "expected faceVarying UVs"


def atlas_uv(uv):
    """SOMA UVs use 3 UDIM tiles (u in [0,3)); pack them into a square 2x2 atlas."""
    tile = np.clip(np.floor(uv[:, 0]), 0, 2)
    local = np.stack([uv[:, 0] - tile, uv[:, 1]], 1)
    off = np.stack([(tile % 2) * 0.5, 0.5 - (tile // 2) * 0.5], 1)  # tile0 top-left, 1 top-right, 2 bottom-left
    return local * 0.5 + off


uv = atlas_uv(uv)

# fan-triangulate polygons; corner indices are face-vertex (= Blender loop) indices
start = np.concatenate([[0], np.cumsum(fvc)[:-1]])
tri_loop = np.array([(s, s + k, s + k + 1) for s, c in zip(start, fvc) for k in range(1, c - 1)])
tri_v, tri_uv = fvi[tri_loop], uvidx[tri_loop]
mesh = trimesh.Trimesh(verts, tri_v, process=False)
vn = mesh.vertex_normals

# rasterise triangle ids into UV space (v up -> image row flipped)
tid = np.full((R, R), -1, np.int32)
uvpx = np.stack([uv[:, 0] * R - 0.5, (1 - uv[:, 1]) * R - 0.5], 1)
for i, t in enumerate(tri_uv):
    poly = np.round(uvpx[t] * 4).astype(np.int32)  # 2-bit subpixel precision
    cv2.fillPoly(tid, [poly], int(i), lineType=cv2.LINE_8, shift=2)
ys, xs = np.nonzero(tid >= 0)
t = tid[ys, xs]
p = np.stack([xs, ys], 1).astype(np.float64)
a, b, c = uvpx[tri_uv[t, 0]], uvpx[tri_uv[t, 1]], uvpx[tri_uv[t, 2]]
v0, v1, v2 = b - a, c - a, p - a
den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
den[np.abs(den) < 1e-12] = 1e-12
w1 = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
w2 = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
bary_px = np.clip(np.stack([1 - w1 - w2, w1, w2], 1), 0, 1)
bary_px /= bary_px.sum(1, keepdims=True)
tv = tri_v[t]
pos = (verts[tv] * bary_px[..., None]).sum(1)
nrm = (vn[tv] * bary_px[..., None]).sum(1)
nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
print(f"{len(pos)} texels covered ({len(pos)/R/R*100:.0f}%)")

# padding: every empty texel copies its nearest covered texel (avoids seams in mips / filtering)
empty = (tid < 0).astype(np.uint8)
_, lab = cv2.distanceTransformWithLabels(empty, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
lut = np.zeros(lab.max() + 1, np.int64)
lut[lab[ys, xs]] = np.arange(len(ys))
fill = lut[lab]  # (R,R) -> index into the covered-texel arrays


def to_image(vals):
    return vals[fill]


def _bilinear(img, x, y):
    H, W = img.shape[:2]
    x, y = np.clip(x, 0, W - 1.001), np.clip(y, 0, H - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    im = img.astype(np.float64)
    return ((im[y0, x0] * (1 - fx) + im[y0, x0 + 1] * fx) * (1 - fy)
            + (im[y0 + 1, x0] * (1 - fx) + im[y0 + 1, x0 + 1] * fx) * fy)


ROOT = Path(__file__).resolve().parent.parent
NEUTRAL = ROOT / "ext" / "SOMA-X" / "assets" / "SOMA_neutral.npz"
LANDMARKER = Path.home() / ".cache" / "frommhr" / "face_landmarker.task"

# Canonical SOMA mid-mesh vertex IDs paired to MediaPipe FaceLandmarker indices:
# (mp_left, mp_right_or_None, vid_left). Right-side IDs are derived via mirror_vert_indices.
_LM_PAIRS = (
    (362, 133, 13791), (263, 33, 5135), (398, 173, 5027), (382, 155, 5049),
    (386, 159, 13734), (385, 158, 4944), (387, 160, 5033),
    (374, 145, 5044), (380, 153, 5142), (373, 144, 5043),
    (336, 107, 4673), (295, 65, 393),
    (6, None, 4505), (1, None, 4516), (2, None, 32), (358, 129, 13611),
    (291, 61, 5096), (0, None, 11), (17, None, 4547),
    (267, 37, 13572), (314, 84, 5370),
    (152, None, 16), (425, 205, 4743), (365, 136, 501),
)
_PROF_MP_IDS = (6, 1, 2, 0, 17, 152, 386, 374, 358, 291, 425)
_EYE_RIM_L = (362, 263, 398, 382, 386, 385, 387, 374, 380, 373)
_EYE_RIM_R = (133, 33, 173, 155, 159, 158, 160, 145, 153, 144)
# MediaPipe eyelid contours, in order around each eye opening (lower lid outer->inner, upper lid inner->outer)
_EYE_OPENINGS = ((33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246),
                 (263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466))


def _load_neutral_meta():
    d = np.load(NEUTRAL)
    mirror = d["mirror_vert_indices"]
    lm_vids = {}
    for ml, mr, vl in _LM_PAIRS:
        lm_vids[ml] = vl
        if mr is not None:
            lm_vids[mr] = int(mirror[vl])
    bags = np.union1d(d["segment_eye_bags"], d["segment_mouth_bag"])
    return lm_vids, bags


def _detect_landmarks(img_rgb):
    if not LANDMARKER.is_file():
        return None
    try:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions
        opts = FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(LANDMARKER)),
                                     num_faces=1, min_face_detection_confidence=0.05,
                                     min_face_presence_confidence=0.05)
        H, W = img_rgb.shape[:2]
        with FaceLandmarker.create_from_options(opts) as fnd:
            # MediaPipe can miss a head that fills the picture or touches an edge (a close profile): retry
            # with a margin of backdrop around it, and map the points back to the picture (as face_reader.py)
            for k in (0, 0.15, 0.3, 0.5):
                p = int(k * max(H, W))
                img = np.pad(img_rgb, ((p, p), (p, p), (0, 0)), mode="edge") if p else img_rgb
                res = fnd.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img)))
                if res.face_landmarks:
                    pts = res.face_landmarks[0]
                    if not p:
                        return pts
                    from types import SimpleNamespace
                    return [SimpleNamespace(x=(q.x * (W + 2 * p) - p) / W, y=(q.y * (H + 2 * p) - p) / H, z=q.z)
                            for q in pts]
        return None
    except Exception:
        return None


def _fit_tps(pts, vals, lam=1e-3):
    """Regularised 2D Thin-Plate Spline mapping pts (M,2) -> vals (M,2)."""
    ctr = pts.mean(0)
    sc = max(float(np.std(pts)), 1.0)
    p = (pts - ctr) / sc
    M = len(p)
    d2 = ((p[:, None, :] - p[None, :, :]) ** 2).sum(-1)
    K = d2 * np.log(np.sqrt(d2) + 1e-12)
    np.fill_diagonal(K, 0.0)
    P = np.column_stack([np.ones(M), p])
    A = np.zeros((M + 3, M + 3), np.float64)
    A[:M, :M] = K + lam * np.eye(M)
    A[:M, M:] = P
    A[M:, :M] = P.T
    sol = np.linalg.solve(A, np.vstack([vals, np.zeros((3, vals.shape[1]))]))
    w, a = sol[:M], sol[M:]

    def eval_tps(q):
        qn = (q - ctr) / sc
        d2q = ((qn[:, None, :] - p[None, :, :]) ** 2).sum(-1)
        Kq = d2q * np.log(np.sqrt(d2q) + 1e-12)
        Pq = np.column_stack([np.ones(len(qn)), qn])
        return Kq @ w + Pq @ a

    return eval_tps


def _solve_pnp_and_tps(rv, lm_vids, mp_ids, lm_pts, W, H, view="front"):
    """Perspective camera (best FOV) + smooth TPS residual warp from 3D rest landmarks to 2D."""
    X = np.array([rv[lm_vids[i]] for i in mp_ids], np.float64)
    x2 = np.array([[lm_pts[i].x * W, lm_pts[i].y * H] for i in mp_ids], np.float64)
    if view == "front":
        # Push eyelid rim targets 2px outward from each eye centre so the bevel samples lashline/skin, not sclera.
        mp_idx = {m: k for k, m in enumerate(mp_ids)}
        for rim_ids in (_EYE_RIM_L, _EYE_RIM_R):
            ks = [mp_idx[m] for m in rim_ids if m in mp_idx]
            if len(ks) >= 4:
                c = x2[ks].mean(0)
                d = x2[ks] - c
                x2[ks] += 2.0 * d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1.0)
    best = None
    for fov in (12, 18, 25, 32, 40, 50, 60):
        f = 0.5 * W / np.tan(np.radians(fov / 2))
        K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], np.float64)
        ok, rvec, tvec = cv2.solvePnP(X, x2, K, None, flags=cv2.SOLVEPNP_EPNP)
        if not ok:
            continue
        ok, rvec, tvec = cv2.solvePnP(X, x2, K, None, rvec, tvec, True, cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            continue
        proj = cv2.projectPoints(X, rvec, tvec, K, None)[0][:, 0]
        err = float(np.linalg.norm(proj - x2, axis=1).mean())
        if best is None or err < best[0]:
            best = (err, fov, K, rvec, tvec, proj)
    if best is None:
        return None
    err, fov, K, rvec, tvec, proj0 = best
    # Outer zero-displacement ring keeps the TPS warp localised to facial features
    ctr = proj0.mean(0)
    rad = max(float(np.linalg.norm(proj0 - ctr, axis=1).max()) * 1.45, 0.25 * W)
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    ring = ctr + rad * np.stack([np.cos(ang), np.sin(ang)], 1)
    tps = None
    try:
        cand = _fit_tps(np.vstack([proj0, ring]), np.vstack([x2 - proj0, np.zeros_like(ring)]), lam=1e-3)
        # Verify the warp is fold-free across the face box
        lo = np.maximum(proj0.min(0) - 40, 0)
        hi = np.minimum(proj0.max(0) + 40, [W, H])
        gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 32), np.linspace(lo[1], hi[1], 32))
        gp = np.stack([gx.ravel(), gy.ravel()], 1)
        dx = (cand(gp + [1.0, 0]) - cand(gp - [1.0, 0])) / 2.0
        dy = (cand(gp + [0, 1.0]) - cand(gp - [0, 1.0])) / 2.0
        detJ = (1 + dx[:, 0]) * (1 + dy[:, 1]) - dx[:, 1] * dy[:, 0]
        if detJ.min() > 0.15:
            tps = cand
        else:
            print(f"  TPS skipped (detJ min={detJ.min():.2f}), using PnP only")
    except np.linalg.LinAlgError:
        pass
    print(f"  PnP fov={fov} mean={err:.2f}px" + (" + TPS" if tps else ""))
    return K, rvec, tvec, tps


def _head_weight_per_texel():
    names = [str(n) for n in pkg["joint_names"]]
    hj = [i for i, n in enumerate(names) if n in ("Head", "HeadEnd", "Jaw", "LeftEye", "RightEye")]
    vw = pkg["mid_weights"][:, hj].sum(1).clip(0, 1)
    return (vw[tv] * bary_px).sum(1), vw, names


def project_face(col, face_json):
    """Head colour from the reader's front + left profile crops, blended over `col` (texels, uint8).

    Uses PnP perspective camera + smooth TPS landmark alignment when MediaPipe detects landmarks
    (falls back to orthographic crown/eye/silhouette framing otherwise). Inner eye/mouth bag texels
    do not receive photo eyeball/teeth colour; they are filled smoothly from the eyelid/lip rim."""
    fj = json.loads(Path(face_json).read_text())
    wd = Path(face_json).parent
    lm_vids, bag_verts = _load_neutral_meta()
    hw, vw, names = _head_weight_per_texel()
    rv = pkg["mid_verts"].astype(np.float64)
    rvn = trimesh.Trimesh(rv, tri_v, process=False).vertex_normals
    rp = (rv[tv] * bary_px[..., None]).sum(1)
    rn = (rvn[tv] * bary_px[..., None]).sum(1)
    rn /= np.linalg.norm(rn, axis=1, keepdims=True) + 1e-9
    in_bag = np.isin(tv, bag_verts).any(1)
    head_idx = np.nonzero(hw > 0.05)[0]

    bw = pkg["bind_world"]
    eye_y = float(np.mean([bw[names.index(e)][1, 3] for e in ("LeftEye", "RightEye")]))
    head = rv[vw > 0.5]
    crown_y = head[:, 1].max()
    band = head[head[:, 1] > eye_y - (crown_y - eye_y)]
    acc, wsum, cover = np.zeros((len(rp), 3)), np.zeros(len(rp)), np.zeros(len(rp))
    nz, nx = rn[:, 2], np.abs(rn[:, 0])
    # Texels landing inside the front picture's eye openings (iris, sclera): the mesh's lid margin, which the
    # face model's eye shape doesn't line up with the photo's exactly. They take no photo colour in any view
    # and are filled from the skin around them, like the eye bags.
    in_eye = np.zeros(len(rp), bool)

    for view, u, ub, wn_ortho, cv_ortho, mp_ids in (
            ("front", rp[:, 0], band[:, 0], np.clip(nz, 0, None) ** 2 + 0.02 * (nz > -0.3),
             np.clip((nz + 0.3) / 0.3, 0, 1), list(lm_vids)),
            ("left", -rp[:, 2], -band[:, 2], nx ** 2, np.clip(nx / 0.4, 0, 1), list(_PROF_MP_IDS))):
        c = fj["crops_px"][view]
        img = cv2.imread(str(wd / f"face_{view}_crop.png"))[..., ::-1]
        if c.get("mirrored"):
            img = img[:, ::-1]
        H, W = img.shape[:2]
        bg = np.median(np.concatenate([img[:20].reshape(-1, 3), img[:, :20].reshape(-1, 3),
                                       img[:, -20:].reshape(-1, 3)]), 0)
        fig = np.abs(img.astype(np.float64) - bg).sum(-1) > 30
        fig_in = cv2.erode(fig.astype(np.uint8), np.ones((5, 5), np.uint8))  # drop 2px anti-aliased backdrop halo

        lm_pts = _detect_landmarks(img)
        reg = _solve_pnp_and_tps(rv, lm_vids, mp_ids, lm_pts, W, H, view=view) if lm_pts is not None else None
        if reg is not None:
            K, rvec, tvec, tps = reg
            rp_v = rp[head_idx].copy()
            rn_v = rn[head_idx].copy()
            if view == "left":  # right side of the head mirrors the left profile
                rp_v[:, 0] = np.abs(rp_v[:, 0])
                rn_v[:, 0] = np.abs(rn_v[:, 0])
            p0 = cv2.projectPoints(rp_v, rvec, tvec, K, None)[0][:, 0]
            if tps is not None:
                p0 = p0 + tps(p0)
            px = np.full(len(rp), -1.0)
            py = np.full(len(rp), -1.0)
            px[head_idx], py[head_idx] = p0[:, 0], p0[:, 1]
            R_cam, _ = cv2.Rodrigues(rvec)
            cam_pos = -(R_cam.T @ tvec.ravel())
            to_cam = cam_pos - rp_v
            to_cam /= np.linalg.norm(to_cam, axis=1, keepdims=True) + 1e-9
            cos_v = np.full(len(rp), -1.0)
            cos_v[head_idx] = (rn_v * to_cam).sum(1)
            if view == "front":
                wn = np.clip(cos_v, 0, None) ** 2 + 0.02 * (cos_v > -0.3)
                cv = np.clip((cos_v + 0.3) / 0.3, 0, 1)
            else:
                # Front view owns forward-facing surfaces (nose bridge, inner eyes); profile takes sides/ears.
                side_only = np.clip((0.45 - nz) / 0.35, 0, 1)
                wn = (nx ** 2) * (cos_v > -0.1) * (side_only ** 2)
                cv = np.clip(nx / 0.4, 0, 1) * (cos_v > -0.1) * side_only
        else:
            sy = (c["eyes_px"] - c["crown_px"]) / (crown_y - eye_y)
            r0, r1 = int(c["crown_px"]), int(min(H, c["eyes_px"] + 0.5 * c["head_px"]))
            cols = np.nonzero(fig[r0:r1].any(0))[0]
            sx = (cols.max() - cols.min()) / (ub.max() - ub.min())
            px = cols.min() + sx * (u - ub.min())
            py = c["crown_px"] + sy * (crown_y - rp[:, 1])
            wn, cv = wn_ortho, cv_ortho

        inside = (px >= 0) & (px < W - 1) & (py >= 0) & (py < H - 1)
        smp = _bilinear(img, px, py)
        on_figure = _bilinear(fig_in[..., None].astype(np.float64), px, py)[:, 0] > 0.99
        if view == "front" and reg is not None:
            opening = np.zeros((H, W), np.uint8)
            for ring in _EYE_OPENINGS:
                cv2.fillPoly(opening, [np.array([[lm_pts[i].x * W, lm_pts[i].y * H] for i in ring], np.int32)], 1)
            # MediaPipe's contour runs a pixel or two inside the lids: grow it onto the lash line, so the
            # texels just outside (the fill's source) are lid, not iris
            eye_w = np.hypot((lm_pts[263].x - lm_pts[362].x) * W, (lm_pts[263].y - lm_pts[362].y) * H)
            grow = max(1, int(round(0.04 * eye_w)))
            opening = cv2.dilate(opening, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
            # the projection ignores occlusion: only texels near the eye sockets can be the lids (not facing
            # tested: the lid margin faces up, away from the camera, and still took photo colour at a low weight)
            near_eye = cKDTree(rv[bag_verts]).query(rp, k=1, distance_upper_bound=0.015, workers=-1)[0] < 0.015
            in_eye = inside & near_eye & (_bilinear(opening[..., None].astype(np.float64), px, py)[:, 0] > 0.5)
            print(f"  {int(in_eye.sum())} texels inside the photo's eye openings, filled from the lids")
        ok = inside & on_figure & ~in_bag & ~in_eye
        w = wn * ok
        acc += w[:, None] * smp
        wsum += w
        cover = np.maximum(cover, cv * ok)

    proj = acc / np.maximum(wsum, 1e-9)[:, None]
    a = np.clip((hw - 0.2) / 0.6, 0, 1) * cover * (wsum > 0)
    a = a * a * (3 - 2 * a)  # smoothstep: soft seams at the neck and where the views fade out
    out = (col * (1 - a[:, None]) + proj * a[:, None]).round().clip(0, 255).astype(np.uint8)
    # Fill inner eye/mouth bags (and the lid margins seen as eye in the photo) from the projected rim
    fill = in_bag | in_eye
    fill_from_rim(out, fill, (~fill) & (hw > 0.5) & (a > 0.5), rp)
    print(f"face projection: {float((a > 0.5).mean()) * 100:.1f}% of texels from the pictures")
    return out, a


def fill_from_rim(out, fill, rim_mask, pts):
    """Colour `fill` texels (in place) from the nearest `rim_mask` texels in 3D, darker deeper in (soft AO).

    The inner eye/mouth bags must not keep what lies in front of them on the source: the eyeball (iris,
    sclera) or teeth. The bag below the eyeball shows in the opening, so it would read as a second iris."""
    if not fill.any() or not rim_mask.any():
        return
    dist, nn = cKDTree(pts[rim_mask]).query(pts[fill], k=8, workers=-1)
    rim_col = np.median(out[rim_mask][nn].astype(np.float64), axis=1)  # median: one stray texel can't spread
    ao = 1.0 - 0.35 * np.clip(dist[:, 0] / 0.008, 0, 1)[:, None]
    out[fill] = (rim_col * ao).round().clip(0, 255).astype(np.uint8)


if args.mode == "scan":
    import torch
    from pygltflib import GLTF2

    from gpu_query import SurfaceQuery, bary, outer_faces_mask
    dev = "cuda"
    params = np.load(fd / "params.npz")
    scan = trimesh.load(args.source, force="mesh", process=False)
    sv = np.asarray(scan.vertices, np.float64) * float(params["scan_scale"])
    sf = np.asarray(scan.faces, np.int64)
    suv = np.asarray(scan.visual.uv, np.float64)
    keep = outer_faces_mask(sv, sf)
    sf = sf[keep]
    print(f"scan: {len(keep)} faces, {int((~keep).sum())} internal removed")
    # smooth scan normals, welded by position (the GLB splits vertices at UV seams)
    _, weld = np.unique(np.round(sv / 1e-6).astype(np.int64), axis=0, return_inverse=True)
    weld = weld.reshape(-1)
    fn = np.cross(sv[sf[:, 1]] - sv[sf[:, 0]], sv[sf[:, 2]] - sv[sf[:, 0]])  # area weighted
    acc = np.zeros((weld.max() + 1, 3))
    for k in range(3):
        np.add.at(acc, weld[sf[:, k]], fn)
    svn = acc[weld]
    svn /= np.linalg.norm(svn, axis=1, keepdims=True) + 1e-12

    g = GLTF2().load(args.source)
    tex_i = g.materials[0].pbrMetallicRoughness.baseColorTexture.index
    bv = g.bufferViews[g.images[g.textures[tex_i].source].bufferView]
    blob = g.binary_blob()[bv.byteOffset or 0:(bv.byteOffset or 0) + bv.byteLength]
    img = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
    print("scan texture", img.shape)

    q = SurfaceQuery(sv, sf, device=dev)
    T = lambda x, dt=torch.float32: torch.as_tensor(np.ascontiguousarray(x), dtype=dt, device=dev)  # noqa: E731
    P, N = T(pos), T(nrm)
    sf_t, suv_t, svn_t = T(sf, torch.long), T(suv), T(svn)
    fn_t = T(fn / (np.linalg.norm(fn, axis=1, keepdims=True) + 1e-20))
    n = len(P)
    best_t = torch.full((n,), float("inf"), device=dev)
    best_h = torch.zeros(n, device=dev)        # signed offset along the fit normal
    best_f = torch.full((n,), -1, dtype=torch.long, device=dev)
    best_uv = torch.zeros(n, 2, device=dev)
    # cage bake: start ray_dist outside the fit surface and walk inwards; take the first hit whose
    # surface faces the same way (the outermost layer, e.g. fabric bridging the cleavage rather than
    # the skin under it). Back-facing hits (another limb in an armpit / between thighs) are stepped over.
    cage = args.ray_dist
    pend = torch.arange(n, device=dev)
    s_off = torch.full((n,), cage, device=dev)  # signed position of each ray origin along N
    for _ in range(6):
        if len(pend) == 0:
            break
        rem = s_off[pend] + cage
        tt, ff, uu = q.ray(P[pend] + N[pend] * s_off[pend, None], -N[pend], float(2 * cage))
        hit = (ff >= 0) & (tt <= rem)
        ok = hit & ((fn_t[ff.clamp(min=0)] * N[pend]).sum(1) > 0.2)
        acc = pend[ok]
        best_h[acc] = s_off[acc] - tt[ok]
        best_t[acc] = best_h[acc].abs()
        best_f[acc] = ff[ok]
        best_uv[acc] = uu[ok]
        step = hit & ~ok  # step just past a back-facing surface and keep going
        s_off[pend[step]] -= tt[step] + 1e-4
        pend = pend[step]
    miss = best_f < 0
    if miss.any():  # fall back to the closest outer-surface point
        cp, _, ff, uu = q.closest(P[miss])
        best_f[miss] = ff.clamp(min=0)
        best_uv[miss] = uu
        best_h[miss] = ((cp - P[miss]) * N[miss]).sum(1)
        best_t[miss] = (cp - P[miss]).norm(dim=1)
    w = bary(best_uv)
    corners = sf_t[best_f]
    hit_p = (T(sv)[corners] * w[..., None]).sum(1)
    pred = P + N * best_h[:, None]
    err = (hit_p - pred).norm(dim=1)[~miss]
    print(f"ray hits {float((~miss).float().mean())*100:.1f}%, |hit - ray point| mean {float(err.mean())*1e3:.3f} mm "
          f"(should be ~0), |offset| mean {float(best_t.mean())*1e3:.2f} mm")

    # albedo: bilinear lookup in the scan texture
    tuv = (suv_t[corners] * w[..., None]).sum(1)
    img_t = torch.from_numpy(np.ascontiguousarray(img)).to(dev).permute(2, 0, 1)[None].float()
    grid = torch.stack([(tuv[:, 0] % 1) * 2 - 1, (1 - tuv[:, 1] % 1) * 2 - 1], 1)[None, None]
    col = torch.nn.functional.grid_sample(img_t, grid, mode="bilinear", padding_mode="border", align_corners=False)
    col = col[0, :, 0].T.clamp(0, 255).round().byte().cpu().numpy()
    # No skin colour from the scan's painted eyeballs: the inner eye/mouth bags (rays hit the eyeball /
    # teeth in front of them), and lid texels whose ray lands on the eyeball (the fit's lid margin
    # rolls into the opening, a lower lid there showed a second iris under the real one)
    from eye_regions import eye_frames, scan_eyeball_faces
    _, bag_verts = _load_neutral_meta()
    in_bag = np.isin(tv, bag_verts).any(1)
    eye_bags = np.load(NEUTRAL)["segment_eye_bags"]
    _, wv_idx = np.unique(weld, return_index=True)
    eyeball_f = scan_eyeball_faces(sv[wv_idx], weld[sf], frames := eye_frames(verts, tri_v, eye_bags))
    on_eyeball = eyeball_f[best_f.cpu().numpy()] & ~miss.cpu().numpy()
    # The geometric patch is the iris/cornea; the painted sclera reaches further. Close to the sockets,
    # texels much less saturated than the skin around are eye too: sclera, iris. Above the eye centre dark
    # ones are kept (the upper lash line); below it the lashes are skin-coloured and dark grey is iris.
    near_d, _ = cKDTree(verts[eye_bags]).query(pos, k=1, distance_upper_bound=0.012, workers=-1)
    hsv = cv2.cvtColor(col[None], cv2.COLOR_RGB2HSV)[0].astype(np.float64)
    ring = (near_d > 0.006) & (near_d < 0.012) & ~in_bag
    skin_s, skin_v = np.median(hsv[ring, 1]), np.median(hsv[ring, 2])
    eye_cy = np.where(pos[:, 0] > (frames[0][0][0] + frames[1][0][0]) / 2, frames[0][0][1], frames[1][0][1])
    below = pos[:, 1] < eye_cy
    eye_col = (near_d < 0.006) & ~in_bag & (hsv[:, 1] < 0.5 * skin_s) & ((hsv[:, 2] > 0.6 * skin_v) | below)
    eye_col |= (near_d < 0.006) & ~in_bag & below & (hsv[:, 2] < 0.35 * skin_v)  # pupil (hue/sat meaningless)
    print(f"scan eyeballs: {int(eyeball_f.sum())} faces; lid texels refilled: {int((on_eyeball & ~in_bag).sum())} "
          f"on them, {int((eye_col & ~on_eyeball).sum())} more by colour (skin S {skin_s:.0f} V {skin_v:.0f})")
    no_scan_col = in_bag | on_eyeball | eye_col
    fill_from_rim(col, no_scan_col, ~no_scan_col & (hsv[:, 1] >= 0.5 * skin_s), pos)
    if args.face:
        col, face_a = project_face(col, args.face)
        # for skin_match.py: the unmatched albedo, and per texel how much of it came from the pictures
        # (R) + which texels are on the mesh rather than padding (G)
        cv2.imwrite(str(fd / "albedo_raw.png"), to_image(col)[..., ::-1])
        region = np.zeros((R, R, 3), np.uint8)
        region[..., 2] = to_image((face_a * 255).round().clip(0, 255).astype(np.uint8))
        region[ys, xs, 1] = 255
        cv2.imwrite(str(fd / "skin_region.png"), region)
    else:  # no face: a previous bake's skin-match inputs no longer belong to this texture
        for stale in ("albedo_raw.png", "skin_region.png", "skin_stats.json"):
            (fd / stale).unlink(missing_ok=True)
    cv2.imwrite(str(fd / "albedo.png"), to_image(col)[..., ::-1])

    # detail normal (object space); faded to the fit's own normal where the fit is far from the scan
    # (e.g. hands, which keep SOMA's shape) so wrong geometry doesn't get painted in
    hn = (svn_t[corners] * w[..., None]).sum(1)
    hn = hn / hn.norm(dim=1, keepdim=True).clamp(min=1e-9)
    fade = ((0.025 - best_t) / 0.01).clamp(0, 1)[:, None]
    # sanity: real skin detail tilts the normal moderately. In folds (under the chin, armpits) the ray
    # lands on the wrong layer or on the scan's noisy fused surface, giving normals 70-180 deg off that
    # flip texel to texel (dark speckle after export). Distrust them: fade out between 50 and 75 deg.
    cos_dev = (hn * N).sum(1)
    c_lo, c_hi = float(np.cos(np.radians(75))), float(np.cos(np.radians(50)))
    trust = ((cos_dev - c_lo) / (c_hi - c_lo)).clamp(0, 1)
    trust = trust * trust * (3 - 2 * trust)
    # ...and by neighbourhood: the fit already follows the scan at the cm scale, so detail normals
    # averaged over a few cm should agree with the fit normal. Where they don't (crumpled/fused scan
    # surface in a fold) the texels can each be < 45 deg off yet form a crumpled patch: fade the region.
    # (weighted by the detail mask so far: hands / mouth / far-from-scan texels are dropped anyway and
    # must not drag their neighbours down)
    tilt = (cos_dev < float(np.cos(np.radians(30)))).cpu().numpy().astype(np.float64)  # "steep" texel
    tw = fade[:, 0].cpu().numpy().astype(np.float64)
    nv = len(verts)
    vs = np.zeros(nv); vw = np.zeros(nv)
    for k in range(3):
        np.add.at(vs, tv[:, k], tilt * tw * bary_px[:, k]); np.add.at(vw, tv[:, k], tw * bary_px[:, k])
    e = np.concatenate([tri_v[:, [0, 1]], tri_v[:, [1, 2]], tri_v[:, [2, 0]]])
    import scipy.sparse as sp
    adj = sp.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(nv, nv)).tocsr()
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(1)).ravel() + 1
    for _ in range(args.tilt_smooth):  # smooth sums and weights alike (normalised convolution)
        vs, vw = (adj @ vs + vs) / deg, (adj @ vw + vw) / deg
    vtilt = vs / np.maximum(vw, 1e-9)
    rtilt = (vtilt[tv] * bary_px).sum(1)
    r_lo, r_hi = args.steep_lo, args.steep_hi  # share of steep texels around: keep below lo, drop above hi
    rtrust = np.clip((r_hi - rtilt) / (r_hi - r_lo), 0, 1)
    rtrust = rtrust * rtrust * (3 - 2 * rtrust)
    pct = np.percentile(rtilt[tw > 0.5], [50, 90, 99, 99.9]) * 100
    print("regional share of >30 deg texels p50/p90/p99/p99.9 (%):", " ".join(f"{x:.1f}" for x in pct))
    trust = trust * T(rtrust)
    fade = fade * trust[:, None]
    live = T(tw > 0.5, torch.bool)
    print(f"normal sanity: {float((trust[live] < 1).float().mean()) * 100:.2f}% of detail texels faded "
          f"({float((trust[live] == 0).float().mean()) * 100:.2f}% fully)")
    if "mid_free" in pkg.files:  # no detail on hands / inner mouth+eyes (their shape is SOMA's, not the scan's)
        fade = fade * T((pkg["mid_free"][tv] * bary_px).sum(1))[:, None].clamp(0, 1) ** 2
    _, bag_verts = _load_neutral_meta()
    fade = fade * T((~np.isin(tv, bag_verts).any(1)).astype(np.float32))[:, None]
    if args.face:  # grafted head came from the photos, not the scan: don't bake scan eye/mouth/nose normals onto it
        hw, _, _ = _head_weight_per_texel()
        ha = np.clip((hw - 0.2) / 0.6, 0, 1)
        ha = ha * ha * (3 - 2 * ha)
        fade = fade * T((1.0 - ha).astype(np.float32))[:, None]
    hn = hn * fade + N * (1 - fade)
    hn = hn / hn.norm(dim=1, keepdim=True).clamp(min=1e-9)
    # and cap what is left at 45 deg off the fit normal
    c_max = float(np.cos(np.radians(45)))
    cd = (hn * N).sum(1, keepdim=True)
    perp = hn - N * cd
    perp = perp / perp.norm(dim=1, keepdim=True).clamp(min=1e-9)
    hn = torch.where(cd < c_max, N * c_max + perp * float(np.sin(np.radians(45))), hn)
    hr = args.height_range
    hgt = (best_h * fade[:, 0]).clamp(-hr, hr)
    h16 = ((hgt / hr) * 0.5 + 0.5) * 65535
    cv2.imwrite(str(fd / "height.png"), to_image(h16.round().cpu().numpy().astype(np.uint16)))
    np.savez(fd / "detail_bake.npz", tri_loop=tri_loop.astype(np.int32), tid=to_image(t).astype(np.int32),
             bary=to_image(bary_px).astype(np.float32), normal=to_image(hn.cpu().numpy()).astype(np.float32))
    (fd / "maps.json").write_text(json.dumps({"height_range_m": hr, "height_encoding": "0.5=fit surface, 1=+range (outwards)",
                                              "normal_map": "tangent space, OpenGL (+Y), MikkTSpace"}, indent=1))
    print("wrote albedo.png, height.png, detail_bake.npz")
else:
    cam = np.load(fd / "camera.npz")
    img = cv2.imread(args.source)[..., ::-1]
    k, cx, bot, H, W = float(cam["k"]), float(cam["cx"]), float(cam["bot"]), int(cam["H"]), int(cam["W"])
    px = pos[:, 0] / k + cx
    py = bot - pos[:, 1] / k
    seen = (nrm[:, 2] > 0.3) & (px >= 0) & (px < W - 1) & (py >= 0) & (py < H - 1)
    # crude occlusion test: z-buffer of projected texel points
    zb = np.full((H, W), -np.inf)
    ix, iy = px[seen].astype(int), py[seen].astype(int)
    np.maximum.at(zb, (iy, ix), pos[seen, 2])
    seen_idx = np.nonzero(seen)[0]
    vis = pos[seen_idx, 2] > zb[iy, ix] - 0.03
    seen_idx = seen_idx[vis]
    col = np.zeros((len(pos), 3), np.uint8)
    col[seen_idx] = img[py[seen_idx].astype(int), px[seen_idx].astype(int)]
    unseen = np.setdiff1d(np.arange(len(pos)), seen_idx)
    _, nn = cKDTree(pos[seen_idx]).query(pos[unseen], k=1, workers=-1)
    col[unseen] = col[seen_idx[nn]]
    print(f"seen {len(seen_idx)/len(pos)*100:.0f}% of texels directly")
    cv2.imwrite(str(fd / "albedo.png"), to_image(col)[..., ::-1])
    print("wrote", fd / "albedo.png")
