"""Tiny orthographic z-buffer splat renderer for quick visual checks (no GL needed)."""
import numpy as np
import cv2


def _shade(points, normals, view_dir):
    if normals is None:
        return np.full(len(points), 0.8)
    return np.clip(np.abs(normals @ view_dir), 0.15, 1.0)


def render_view(layers, axis="front", res=700, bounds=None):
    """layers: list of (points(N,3), normals(N,3)|None, rgb tuple). Y-up, +Z toward camera for 'front'."""
    allp = np.concatenate([l[0] for l in layers])
    if bounds is None:
        lo, hi = allp.min(0), allp.max(0)
    else:
        lo, hi = bounds
    if axis == "front":
        u, v, d, vd = 0, 1, 2, np.array([0, 0, 1.0])
        flip_u = 1
    elif axis == "side":  # looking from +X toward -X
        u, v, d, vd = 2, 1, 0, np.array([1.0, 0, 0])
        flip_u = -1
    else:
        raise ValueError(axis)
    span = max(hi[u] - lo[u], hi[v] - lo[v]) * 1.05
    cu, cv = (hi[u] + lo[u]) / 2, (hi[v] + lo[v]) / 2
    img = np.full((res, res, 3), 255, np.uint8)
    zbuf = np.full((res, res), -np.inf)
    for pts, nrm, rgb in layers:
        s = _shade(pts, nrm, vd)
        px = ((flip_u * (pts[:, u] - cu)) / span + 0.5) * (res - 1)
        py = (0.5 - (pts[:, v] - cv) / span) * (res - 1)
        px, py = px.astype(int), py.astype(int)
        ok = (px >= 0) & (px < res) & (py >= 0) & (py < res)
        z = pts[:, d] * (1 if axis == "front" else 1)
        order = np.argsort(z[ok])
        pxo, pyo, zo, so = px[ok][order], py[ok][order], z[ok][order], s[ok][order]
        for dx in (0, 1):
            for dy in (0, 1):
                xx, yy = np.clip(pxo + dx, 0, res - 1), np.clip(pyo + dy, 0, res - 1)
                closer = zo >= zbuf[yy, xx]
                zbuf[yy[closer], xx[closer]] = zo[closer]
                col = (np.array(rgb)[None] * so[closer, None]).astype(np.uint8)
                img[yy[closer], xx[closer]] = col
    return img


def mesh_layer(verts, faces, rgb, n=250000):
    import trimesh
    m = trimesh.Trimesh(verts, faces, process=False)
    p, fid = trimesh.sample.sample_surface(m, n, seed=0)
    return (p, m.face_normals[fid], rgb)


def save_views(path, layers, res=700):
    allp = np.concatenate([l[0] for l in layers])
    b = (allp.min(0), allp.max(0))
    img = np.concatenate([render_view(layers, "front", res, b), render_view(layers, "side", res, b)], 1)
    cv2.imwrite(str(path), img[..., ::-1])
