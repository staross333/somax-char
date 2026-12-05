"""What the web page needs to show a baked texture on the fitted rest mesh, before any export."""
import json
import struct
from pathlib import Path

import numpy as np


def _atlas_uv(uv):
    """As in bake_texture.py: SOMA's 3 UDIM tiles (u in [0,3)) packed into a square 2x2 atlas."""
    tile = np.clip(np.floor(uv[:, 0]), 0, 2)
    local = np.stack([uv[:, 0] - tile, uv[:, 1]], 1)
    off = np.stack([(tile % 2) * 0.5, 0.5 - (tile // 2) * 0.5], 1)
    return local * 0.5 + off


def _fan(counts):
    """Fan triangulation of polygons given their corner counts -> (T, 3) corner indices."""
    start = np.concatenate([[0], np.cumsum(counts)[:-1]])
    return np.array([(s, s + k, s + k + 1) for s, c in zip(start, counts) for k in range(1, c - 1)])


def textured_mesh(pkg_path):
    """bytes: u32 header length, JSON header (space padded to 4), then
    mesh vertex of each split vertex u32 (N), atlas uv f32 (N,2), triangles u32 (F,3),
    eyeball positions f32 (E,3), linear colours f32 (E,3), triangles u32 (G,3). Rest frame."""
    pkg_path = Path(pkg_path)
    pkg = np.load(pkg_path)
    uv = _atlas_uv(pkg["mid_uv"])
    corners = _fan(pkg["mid_fvc"])
    pairs = np.stack([pkg["mid_fvi"][corners], pkg["mid_uvidx"][corners]], -1).reshape(-1, 2)
    split, tri = np.unique(pairs, axis=0, return_inverse=True)  # a vertex on a UV seam becomes two

    eye_pos, eye_col, eye_tri = [np.zeros((0, 3))], [np.zeros((0, 3))], [np.zeros((0, 3), int)]
    eyes_path = pkg_path.with_name("eyes.npz")
    if eyes_path.exists() and eyes_path.stat().st_mtime >= pkg_path.stat().st_mtime:
        eyes = np.load(eyes_path)
        n = 0
        for side in ("Left", "Right"):
            v = eyes[f"{side}_verts"]
            eye_pos.append(v)
            eye_col.append(eyes[f"{side}_col"])
            eye_tri.append(eyes[f"{side}_fvi"][_fan(eyes[f"{side}_fvc"])] + n)
            n += len(v)
    eye_pos, eye_col, eye_tri = map(np.concatenate, (eye_pos, eye_col, eye_tri))

    js = json.dumps(dict(verts=len(split), tris=len(corners), eye_verts=len(eye_pos), eye_tris=len(eye_tri),
                         head_joint=[str(n) for n in pkg["joint_names"]].index("Head"))).encode()
    js += b" " * (-len(js) % 4)
    buffers = [split[:, 0].astype("<u4"), uv[split[:, 1]].astype("<f4"), tri.reshape(-1, 3).astype("<u4"),
               eye_pos.astype("<f4"), eye_col.astype("<f4"), eye_tri.astype("<u4")]
    return struct.pack("<I", len(js)) + js + b"".join(b.tobytes() for b in buffers)
