"""Put HairDeck hair (GLBs downloaded from the demo, data/hair) on a fitted SOMA body.

The GLBs are in HairDeck's "head frame", where a fixed ellipsoid (the head proxy) stands in for the skull. We fit that
ellipsoid to the cranium of the fitted rest mesh (per-axis scale, kept close to uniform, + translation), push whatever
still sinks into the body back out, and rebuild the spring-bone rig the files don't carry:
  - cards: the hair_cards mesh lists card after card, 4 vertices per ring; (v0 + v2) / 2 is the ring centre;
  - chains: the spring_chains mesh is only a picture of them (per chain: an 18-vertex tube per segment, then a
    42-vertex sphere per joint), so the joint positions are the sphere centres. Stiffness is not in the GLB; it is read
    from a chains_seed<N>.json next to it when there is one.
The card -> chain binding follows hairdeck/spring/sim.py (https://github.com/hyz317/HairDeck, Apache-2.0). The spring
simulation itself runs in the web viewer. Frames: y up, face toward +z, metres.
"""
import json
import re
import struct
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

HAIR_DIR = Path(__file__).resolve().parent.parent / "data" / "hair"

# HairDeck's head proxy (hairdeck/vis/head_proxy.py), recovered from the head_proxy mesh of its GLBs: radii are
# (0.405, 0.5, 0.5) x the canonical face width
PROXY_W = 0.12760
PROXY_C = np.array([0.0, 0.42202, 0.00028])
PROXY_R = np.array([0.405, 0.5, 0.5]) * PROXY_W

ASSIGN, RAMP = 0.4, 0.05  # card -> chain distance limit and root weight ramp, in face widths (HairDeck sim.py)
DEFAULT_STIFFNESS = 0.6   # used when there is no chains json (HairDeck predicts 0..1 per chain)

_CTYPE = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


# ------------------------------------------------------------------ files

def list_hairs():
    """{name: {"cards": path, "chains": path | None}}. name_nohead.glb / name_chains.glb / name.glb are one hair;
    sub-folders keep downloads that share a file name apart."""
    groups = {}
    if HAIR_DIR.exists():
        for f in sorted(HAIR_DIR.rglob("*.glb")):
            m = re.fullmatch(r"(.*?)(_nohead|_chains)?", f.stem)
            name = (f.parent.relative_to(HAIR_DIR) / m.group(1)).as_posix()
            groups.setdefault(name, {})[m.group(2) or "_head"] = f
    return {name: {"cards": v.get("_nohead") or v.get("_head") or v.get("_chains"),
                   "chains": v.get("_chains")} for name, v in groups.items()}


def _read_glb(path):
    """{node name: {"pos", "idx", "color" (linear RGB per vertex, material colour applied), "uv" or None}}"""
    data = Path(path).read_bytes()
    jlen = struct.unpack_from("<I", data, 12)[0]
    g = json.loads(data[20:20 + jlen])
    blob = data[20 + jlen + 8:]

    def acc(i):
        a = g["accessors"][i]
        bv = g["bufferViews"][a["bufferView"]]
        dt, nc = np.dtype(_CTYPE[a["componentType"]]), _NCOMP[a["type"]]
        stride = bv.get("byteStride") or dt.itemsize * nc
        start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        raw = np.frombuffer(blob, np.uint8, stride * (a["count"] - 1) + dt.itemsize * nc, start)
        rows = raw[np.arange(a["count"])[:, None] * stride + np.arange(dt.itemsize * nc)[None]]
        out = rows.copy().view(dt).reshape(a["count"], nc)
        return out / np.iinfo(dt).max if a.get("normalized") else out

    meshes = {}
    for node in g["nodes"]:
        if "mesh" not in node:
            continue
        prim = g["meshes"][node["mesh"]]["primitives"][0]
        pos = acc(prim["attributes"]["POSITION"]).astype(np.float64)
        mat = g.get("materials", [{}])[prim.get("material", 0)]
        base = np.array(mat.get("pbrMetallicRoughness", {}).get("baseColorFactor", [1, 1, 1, 1])[:3])
        col = np.tile(base, (len(pos), 1))
        if "COLOR_0" in prim["attributes"]:
            col = col * acc(prim["attributes"]["COLOR_0"])[:, :3]
        idx = acc(prim["indices"]).reshape(-1, 3).astype(np.int64)
        uv = acc(prim["attributes"]["TEXCOORD_0"]) if "TEXCOORD_0" in prim["attributes"] else None
        meshes[node.get("name", "")] = dict(pos=pos, idx=idx, color=col, uv=uv)
    return meshes


def _components(n, tri):
    """Vertex index arrays of the connected components, in order of their first vertex."""
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]]])
    _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
    parts = [np.flatnonzero(lab == k) for k in range(lab.max() + 1)]
    return sorted(parts, key=lambda p: p[0])


def _split_cards(mesh):
    """Vertex indices per card. Cards follow each other, 4 vertices per ring, and the texture v runs from root to tip
    (glTF stores 1 - v), so a card starts where it jumps back to the root. Connectivity can't be used: HairDeck drops
    zero-area triangles, which leaves some vertices of pinched rings unconnected."""
    n, uv = len(mesh["pos"]), mesh["uv"]
    if uv is None or n % 4 or not np.allclose(uv[:, 0].reshape(-1, 4), [0, 0.5, 1, 0.5], atol=1e-4):
        raise ValueError("hair_cards is not laid out as 4 vertices per ring (not a HairDeck export?)")
    v = uv[::4, 1]
    starts = 4 * (np.flatnonzero(np.diff(v) > 1e-6) + 1)
    return np.split(np.arange(n), starts)


def _chains_from_tubes(mesh):
    chains, cur, last = [], [], None
    for part in _components(len(mesh["pos"]), mesh["idx"]):
        kind = {18: "tube", 42: "joint"}.get(len(part))
        if kind is None:
            raise ValueError(f"unexpected {len(part)}-vertex part in the spring_chains mesh")
        if kind == "tube" and last == "joint":
            chains.append(np.array(cur))
            cur = []
        if kind == "joint":
            cur.append(mesh["pos"][part].mean(0))
        last = kind
    if cur:
        chains.append(np.array(cur))
    return chains


def load_hair(name):
    entry = list_hairs()[name]
    cards_glb = _read_glb(entry["cards"])
    mesh = cards_glb["hair_cards"]
    cards = _split_cards(mesh)
    chains, stiffness, stiff_source = [], [], "none"
    if entry["chains"] is not None:
        chains = _chains_from_tubes(_read_glb(entry["chains"])["spring_chains"])
        chains = [c for c in chains if len(c) >= 2]
        stiffness, stiff_source = [DEFAULT_STIFFNESS] * len(chains), "default"
        f = entry["chains"]
        js = f.with_name(re.sub(r"^hair_", "chains_", f.stem.replace("_chains", "")) + ".json")
        if js.exists():
            pred = [c for c in json.loads(js.read_text()) if len(c["joints"]) >= 2]
            if len(pred) == len(chains):
                stiffness, stiff_source = [float(c["stiffness"]) for c in pred], js.name
    return mesh, cards, chains, stiffness, stiff_source


# ------------------------------------------------------------------ head fit

def _head_mask(V, weights, names):
    head_like = [i for i, n in enumerate(names) if re.search(r"Head|Eye|Jaw|Tongue|Teeth", n)]
    return weights[:, head_like].sum(1) > 0.5


def fit_head(V, weights, names, bind_world):
    """Ellipsoid (centre, radii) on the cranium: the crown and forehead above the brows and the back of the head, which
    leaves the ears and face out. Its axis ratios are pulled toward the proxy's."""
    joint = {n: bind_world[i, :3, 3] for i, n in enumerate(names)}
    eye_y = (joint["LeftEye"][1] + joint["RightEye"][1]) / 2
    mid_x = joint["Head"][0]
    head = V[_head_mask(V, weights, names)]
    sel = (head[:, 1] > eye_y + 0.028) | ((head[:, 2] < joint["Head"][2] - 0.03) & (head[:, 1] > eye_y - 0.03))
    P = head[sel]
    if len(P) < 100:
        raise ValueError("could not find the cranium on the fitted mesh")
    top = head[:, 1].max()

    def split(x):
        return np.array([mid_x, x[0], x[1]]), np.exp(x[2:5])

    def res(x):
        c, r = split(x)
        d = P - c
        rho = np.linalg.norm(d / r, axis=1)
        dist = (rho - 1) * np.linalg.norm(d, axis=1) / np.maximum(rho, 1e-9)  # radial distance to the surface
        scale = x[2:5] - np.log(PROXY_R)
        return np.concatenate([dist / np.sqrt(len(P)), 0.04 * (scale - scale.mean()), [0.7 * (c[1] + r[1] - top)]])

    x0 = np.r_[eye_y + 0.02, P[:, 2].mean(), np.log(PROXY_R * 1.5)]
    sol = least_squares(res, x0, loss="soft_l1", f_scale=0.001)
    c, r = split(sol.x)
    d = P - c
    rho = np.linalg.norm(d / r, axis=1)
    err = np.abs(rho - 1) * np.linalg.norm(d, axis=1) / rho
    return c, r, float(np.median(err))


# ------------------------------------------------------------------ collisions

def _surface_samples(V, tri):
    """Points + outward normals over the mesh (vertices, edge midpoints, face centres)."""
    a, b, c = V[tri[:, 0]], V[tri[:, 1]], V[tri[:, 2]]
    fn = np.cross(b - a, c - a)
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, tri[:, k], fn)
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
    fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    pts, nrm = [V, (a + b + c) / 3], [vn, fn]
    for i, j in ((0, 1), (1, 2), (2, 0)):
        pts.append((V[tri[:, i]] + V[tri[:, j]]) / 2)
        n = vn[tri[:, i]] + vn[tri[:, j]]
        nrm.append(n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12))
    return np.concatenate(pts), np.concatenate(nrm)


class Body:
    def __init__(self, V, tri):
        self.P, self.N = _surface_samples(V, tri)
        self.tree = cKDTree(self.P)

    def push(self, X, margin, reach=0.05):
        """Offsets that bring the points X at least `margin` outside the surface (zero for points already there)."""
        dist, i = self.tree.query(X, k=8)
        sd = np.einsum("mkc,mkc->mk", X[:, None] - self.P[i], self.N[i])
        sd = np.median(sd[:, :4], axis=1)  # a few neighbours: one stray normal (lids, ears, lips) can't decide
        n = self.N[i[:, :4]].mean(1)
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        depth = np.where(dist[:, 0] < reach, np.maximum(margin - sd, 0), 0)
        return n * depth[:, None]


def _push_polyline(body, J, margin):
    """Push a root-first polyline (n, 3) out of the body and smooth the offsets so that it keeps its shape."""
    total = np.zeros_like(J)
    margin = np.broadcast_to(margin, len(J))
    for _ in range(4):
        off = body.push(J + total, margin)
        if not off.any():
            break
        total += off
        if len(J) > 2:
            sm = total.copy()
            sm[1:-1] = (total[:-2] + 2 * total[1:-1] + total[2:]) / 4
            longer = np.linalg.norm(sm, axis=1) > np.linalg.norm(total, axis=1)
            total = np.where(longer[:, None], sm, total)  # spread to neighbours, never undo a push
    return total


# ------------------------------------------------------------------ skinning (HairDeck sim.skin_blend)

def _project(P, J):
    a, ab = J[:-1], np.diff(J, axis=0)
    l2 = np.maximum((ab ** 2).sum(1), 1e-12)
    u = np.clip(((P[:, None] - a[None]) * ab[None]).sum(-1) / l2[None], 0, 1)
    dist = np.linalg.norm(P[:, None] - (a[None] + u[..., None] * ab[None]), axis=-1)
    k = dist.argmin(1)
    r = np.arange(len(P))
    cum = np.r_[0, np.cumsum(np.sqrt(l2))]
    return dist[r, k], k, u[r, k], cum[k] + u[r, k] * np.sqrt(l2[k])


def _bind(verts, centre, chains, face_w):
    """One card: (chain or -1, segment, neighbour segment, weight toward the chain, share of `segment`) per vertex."""
    n = len(verts)
    seg, seg2 = np.zeros(n, int), np.zeros(n, int)
    w, alpha = np.zeros(n), np.ones(n)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(centre, axis=0), axis=1))]
    t = np.linspace(0, d[-1], 16)
    line = np.stack([np.interp(t, d, centre[:, k]) for k in range(3)], 1)
    best, best_d = -1, ASSIGN * face_w
    for ci, J in enumerate(chains):
        dm = _project(line[int(0.4 * len(line)):], J)[0].mean()
        if dm < best_d:
            best, best_d = ci, dm
    if best >= 0:
        _, seg, u, arc = _project(verts, chains[best])
        w = np.clip(arc / (RAMP * face_w), 0, 1)
        seg2 = seg.copy()
        lo = (u < 0.5) & (seg > 0)
        hi = (u > 0.5) & (seg < len(chains[best]) - 2)
        seg2[lo], alpha[lo] = seg[lo] - 1, 0.5 + u[lo]
        seg2[hi], alpha[hi] = seg[hi] + 1, 1.5 - u[hi]
    return np.full(n, best), seg, seg2, w, alpha


# ------------------------------------------------------------------ body colliders for the simulation

# (joint carrying it, segment start joint, end joint, share of the distance percentile used as radius)
_CAPSULES = [("Neck1", "Neck1", "Head"), ("Chest", "Chest", "Neck1"),
             ("LeftShoulder", "LeftShoulder", "LeftArm"), ("RightShoulder", "RightShoulder", "RightArm"),
             ("LeftArm", "LeftArm", "LeftForeArm"), ("RightArm", "RightArm", "RightForeArm")]


def _colliders(V, weights, names, bind_world, head_c, head_r):
    """Spheres in the rest frame, each following one joint."""
    pos = {n: bind_world[i, :3, 3] for i, n in enumerate(names)}
    dom = weights.argmax(1)
    out = [dict(joint=names.index("Head"), c=head_c.tolist(), r=float(head_r.min()))]
    for joint, a, b in _CAPSULES:
        A, B = pos[a], pos[b]
        own = V[dom == names.index(joint)]
        if len(own) < 20:
            continue
        if joint == "Chest":  # a torso is wide and flat: two side by side capsules across the upper chest
            lo, hi = own.min(0), own.max(0)
            r = float((hi[2] - lo[2]) / 2 * 0.9)
            zc = (hi[2] + lo[2]) / 2
            for y in np.linspace(A[1] + 0.06, B[1] - r * 0.75, 3):
                for x in np.linspace(-0.06, 0.06, 3):
                    out.append(dict(joint=names.index(joint), c=[float(x), float(y), float(zc)], r=r))
            continue
        ab = B - A
        u = np.clip((own - A) @ ab / (ab @ ab), 0, 1)
        r = float(np.percentile(np.linalg.norm(own - (A + u[:, None] * ab), axis=1), 35))
        for s in np.linspace(0, 1, 4):
            out.append(dict(joint=names.index(joint), c=(A + s * ab).tolist(), r=r))
    return out


# ------------------------------------------------------------------ build

def _similarity(src, dst):
    """4x4 similarity with dst ~= s R src + t (Umeyama)."""
    ms, md = src.mean(0), dst.mean(0)
    A, B = src - ms, dst - md
    U, S, Vt = np.linalg.svd(B.T @ A)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / (A ** 2).sum()
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = s * R, md - s * R @ ms
    return M


def build(name, pkg_path, triangles, size=1.0, up=0.0, forward=0.0, collide=True):
    """The hair on the rest mesh of a fit package -> bytes: u32 header length, JSON header (space padded to 4), then
    position f32 (V,3), linear colour f32 (V,3), triangles u32 (F,3), chain i32 (V), segment u32 (V),
    neighbour segment u32 (V), chain weight f32 (V), segment share f32 (V).
    size / up / forward (metres): manual corrections on top of the automatic head fit."""
    header, arrays = build_arrays(name, pkg_path, triangles, size, up, forward, collide)
    js = json.dumps(header).encode()
    js += b" " * (-len(js) % 4)
    return struct.pack("<I", len(js)) + js + b"".join(a.tobytes() for a in arrays.values())


def export_npz(out_path, name, pkg_path, triangles, size=1.0, up=0.0, forward=0.0, collide=True):
    """The same hair for the Blender export (blender_export.py --hair): the arrays of build(), plus the chain joints
    flattened (chain_joints (K,3), chain_start (C+1)) and their stiffness."""
    header, arrays = build_arrays(name, pkg_path, triangles, size, up, forward, collide)
    joints = [np.asarray(c["joints"], np.float32).reshape(-1, 3) for c in header["chains"]]
    np.savez(out_path, **arrays, head_joint=header["head_joint"],
             chain_joints=np.concatenate(joints) if joints else np.zeros((0, 3), np.float32),
             chain_start=np.r_[0, np.cumsum([len(j) for j in joints])].astype(np.int32),
             chain_stiffness=np.array([c["stiffness"] for c in header["chains"]], np.float32))
    return header


def build_arrays(name, pkg_path, triangles, size=1.0, up=0.0, forward=0.0, collide=True):
    """(JSON header, {name: little-endian array} in build()'s byte order)"""
    mesh, cards, chains, stiffness, stiff_source = load_hair(name)
    pkg = np.load(pkg_path)
    V = pkg["mid_verts"].astype(np.float64)
    weights = pkg["mid_weights"]
    names = [str(n) for n in pkg["joint_names"]]
    bind_world = pkg["bind_world"].astype(np.float64)
    tri = np.asarray(triangles, np.int64).reshape(-1, 3)

    head_c, head_r, fit_err = fit_head(V, weights, names, bind_world)
    scale = head_r / PROXY_R * size
    centre = head_c + np.array([0, up, forward])

    def place(p):
        return (p - PROXY_C) * scale + centre

    pos = place(mesh["pos"])
    chains = [place(J) for J in chains]
    n_pushed = 0
    if collide:
        body = Body(V, tri)
        for card in cards:
            ring = pos[card].reshape(-1, 4, 3)
            mid = (ring[:, 0] + ring[:, 2]) / 2
            thick = np.linalg.norm(ring[:, 1] - ring[:, 3], axis=1)
            off = _push_polyline(body, mid, 0.0025 + thick / 2)
            n_pushed += int((np.linalg.norm(off, axis=1) > 0.002).sum())
            pos[card] = (ring + off[:, None]).reshape(-1, 3)
        chains = [J + _push_polyline(body, J, 0.005) for J in chains]

    face_w = PROXY_W * float(scale.mean())
    nv = len(pos)
    ch = np.full(nv, -1)
    seg, seg2 = np.zeros(nv, int), np.zeros(nv, int)
    w, alpha = np.zeros(nv), np.ones(nv)
    for card in cards:
        ring = pos[card].reshape(-1, 4, 3)
        ch[card], seg[card], seg2[card], w[card], alpha[card] = _bind(pos[card], (ring[:, 0] + ring[:, 2]) / 2,
                                                                      chains, face_w)

    # rest -> pose of the fit over the scan, from the head vertices (it is a rigid motion of the head)
    posed = None
    if "posed_mid" in pkg.files:
        m = _head_mask(V, weights, names) & (V[:, 1] > head_c[1])
        posed = _similarity(V[m], pkg["posed_mid"][m].astype(np.float64)).tolist()

    header = dict(
        name=name, verts=nv, tris=len(mesh["idx"]), cards=len(cards),
        cards_on_chain=int(sum(ch[c[0]] >= 0 for c in cards)),
        chains=[dict(joints=J.round(6).tolist(), stiffness=s) for J, s in zip(chains, stiffness)],
        stiffness_source=stiff_source, head_joint=names.index("Head"), joints=names,
        bind=[bind_world[i].round(7).tolist() for i in range(len(names))], posed=posed,
        colliders=_colliders(V, weights, names, bind_world, head_c, head_r),
        fit=dict(centre=head_c.round(4).tolist(), radii=head_r.round(4).tolist(),
                 scale=(head_r / PROXY_R).round(3).tolist(), median_error_mm=round(fit_err * 1000, 2),
                 rings_pushed=n_pushed))
    return header, dict(pos=pos.astype("<f4"), color=mesh["color"].astype("<f4"), idx=mesh["idx"].astype("<u4"),
                        chain=ch.astype("<i4"), seg=seg.astype("<u4"), seg2=seg2.astype("<u4"), w=w.astype("<f4"),
                        alpha=alpha.astype("<f4"))
