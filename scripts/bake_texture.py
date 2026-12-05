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


def project_face(col, face_json):
    """Head colour from the reader's front + left profile crops, blended over `col` (texels, uint8).

    Orthographic cameras registered like the reader frames a picture: the crown row, the eye row and
    the head's middle column in the picture match the rest-pose head's top, its eye joints' height and
    the middle of its extent over the same band. The profile ignores x, so the right side of the head
    takes the mirrored left profile. Texels neither picture sees well keep the scan's colour."""
    fj = json.loads(Path(face_json).read_text())
    wd = Path(face_json).parent
    names = [str(n) for n in pkg["joint_names"]]
    hj = [i for i, n in enumerate(names) if n in ("Head", "HeadEnd", "Jaw", "LeftEye", "RightEye")]
    rv = pkg["mid_verts"].astype(np.float64)
    vw = pkg["mid_weights"][:, hj].sum(1).clip(0, 1)
    rvn = trimesh.Trimesh(rv, tri_v, process=False).vertex_normals
    rp = (rv[tv] * bary_px[..., None]).sum(1)
    rn = (rvn[tv] * bary_px[..., None]).sum(1)
    rn /= np.linalg.norm(rn, axis=1, keepdims=True) + 1e-9
    hw = (vw[tv] * bary_px).sum(1)
    bw = pkg["bind_world"]
    eye_y = float(np.mean([bw[names.index(e)][1, 3] for e in ("LeftEye", "RightEye")]))
    head = rv[vw > 0.5]
    crown_y = head[:, 1].max()
    band = head[head[:, 1] > eye_y - (crown_y - eye_y)]  # crown .. eyes + h/2, h = 2 (crown - eyes)
    acc, wsum, cover = np.zeros((len(rp), 3)), np.zeros(len(rp)), np.zeros(len(rp))
    nz, nx = rn[:, 2], np.abs(rn[:, 0])
    # u: the picture's horizontal axis in rest space (front: +x to the right; left profile: face, +z, to the left)
    # wn: how much each view counts; cv: whether the view covers the texel at all. Surfaces facing up/down
    # (lips, nostrils, eyelid margins) face neither camera but must still take the picture, never the scan.
    for view, u, ub, wn, cv in (
            ("front", rp[:, 0], band[:, 0], np.clip(nz, 0, None) ** 2 + 0.02 * (nz > -0.3), np.clip((nz + 0.3) / 0.3, 0, 1)),
            ("left", -rp[:, 2], -band[:, 2], nx ** 2, np.clip(nx / 0.4, 0, 1))):
        c = fj["crops_px"][view]
        img = cv2.imread(str(wd / f"face_{view}_crop.png"))[..., ::-1]
        if c.get("mirrored"):
            img = img[:, ::-1]
        H, W = img.shape[:2]
        bg = np.median(np.concatenate([img[:20].reshape(-1, 3), img[:, :20].reshape(-1, 3),
                                       img[:, -20:].reshape(-1, 3)]), 0)
        fig = np.abs(img.astype(np.float64) - bg).sum(-1) > 30
        # vertical: crown and eye rows; horizontal: the head's silhouette over the same band (the person's
        # head proportions differ from the fitted head's, one scale for both axes would drift sideways)
        sy = (c["eyes_px"] - c["crown_px"]) / (crown_y - eye_y)  # px per metre
        r0, r1 = int(c["crown_px"]), int(min(H, c["eyes_px"] + 0.5 * c["head_px"]))
        cols = np.nonzero(fig[r0:r1].any(0))[0]
        sx = (cols.max() - cols.min()) / (ub.max() - ub.min())
        px = cols.min() + sx * (u - ub.min())
        py = c["crown_px"] + sy * (crown_y - rp[:, 1])
        inside = (px >= 0) & (px < W - 1) & (py >= 0) & (py < H - 1)
        smp = _bilinear(img, px, py)
        on_figure = np.abs(smp - bg).sum(1) > 30  # don't paint the backdrop onto the head
        ok = inside & on_figure
        w = wn * ok
        acc += w[:, None] * smp
        wsum += w
        cover = np.maximum(cover, cv * ok)
    proj = acc / np.maximum(wsum, 1e-9)[:, None]
    a = np.clip((hw - 0.2) / 0.6, 0, 1) * cover * (wsum > 0)
    a = a * a * (3 - 2 * a)  # smoothstep: soft seams at the neck and where the views fade out
    print(f"face projection: {float((a > 0.5).mean()) * 100:.1f}% of texels from the pictures")
    return (col * (1 - a[:, None]) + proj * a[:, None]).round().clip(0, 255).astype(np.uint8)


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
    if args.face:
        col = project_face(col, args.face)
    cv2.imwrite(str(fd / "albedo.png"), to_image(col)[..., ::-1])

    # detail normal (object space); faded to the fit's own normal where the fit is far from the scan
    # (e.g. hands, which keep SOMA's shape) so wrong geometry doesn't get painted in
    hn = (svn_t[corners] * w[..., None]).sum(1)
    hn = hn / hn.norm(dim=1, keepdim=True).clamp(min=1e-9)
    fade = ((0.025 - best_t) / 0.01).clamp(0, 1)[:, None]
    if "mid_free" in pkg.files:  # no detail on hands / inner mouth+eyes (their shape is SOMA's, not the scan's)
        fade = fade * T((pkg["mid_free"][tv] * bary_px).sum(1))[:, None].clamp(0, 1) ** 2
    hn = hn * fade + N * (1 - fade)
    hn = hn / hn.norm(dim=1, keepdim=True).clamp(min=1e-9)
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
