"""Display A-pose: a corrected rest pose for showing / exporting a fitted character.

SOMA's bind pose (the rest mesh) has bent elbows, forearms forward and a forward head, which on slim, long-limbed
bodies reads as a slouch. The skinning bind stays SOMA's (clips are SOMA local rotations on those joint frames);
this only computes a pose shown when no clip plays:
  - back / neck / head: the scan's own posture (the fitted scan pose), pitch only so it stays symmetric;
    the legs keep their bind orientation and the feet stay where they were;
  - clavicles: the scan's rotation relative to the chest, left/right averaged (SOMA's bind droops them, which
    lowers the shoulders and squeezes the upper chest); the upper arms keep their bind (A-pose) direction;
  - arms: elbows straightened to a small natural bend, the arm swung into the body's frontal plane.
`amount` (0..1) scales every joint's rotation away from the bind pose.
Pure numpy: used by the web server and by blender_export.py.
The fit package also carries this pose as a rest pose (apose_* keys, see rebind_arrays), and the exports are
bound in it.
"""
from pathlib import Path

import numpy as np

TORSO = ("Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head")
LEGS = ("LeftLeg", "RightLeg")
ELBOW_BEND_DEG = 6.0  # bend left in the straightened elbow: a fully locked arm looks stiff
DEFAULT_AMOUNT = 1.0


def rotvec_to_mat(r):
    r = np.asarray(r, np.float64)
    a = np.linalg.norm(r)
    if a < 1e-12:
        return np.eye(3)
    k = r / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def mat_to_rotvec(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    a = np.arccos(c)
    if a < 1e-9:
        return np.zeros(3)
    if a > np.pi - 1e-4:  # near 180 deg: axis from the symmetric part
        w, V = np.linalg.eigh((R + R.T) / 2)
        return V[:, np.argmax(w)] * a
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return v / (2 * np.sin(a)) * a


def rot_between(a, b):
    """Smallest rotation taking direction a to direction b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    ax = np.cross(a, b)
    s = np.linalg.norm(ax)
    if s < 1e-9:
        return np.eye(3)
    return rotvec_to_mat(ax / s * np.arctan2(s, a @ b))


def fk(bind_world, parents, local_rot):
    """World transforms with bind offsets and local rotations: G_j = G_p @ L_bind_j @ R_j."""
    bw = bind_world.astype(np.float64)
    J = len(bw)
    G = np.zeros_like(bw)
    for j in range(J):
        p = parents[j]
        if p < 0 or p == j:
            L = bw[j].copy()
            P = np.eye(4)
        else:
            L = np.linalg.inv(bw[p]) @ bw[j]
            P = G[p]
        L[:3, :3] = L[:3, :3] @ local_rot[j]
        G[j] = P @ L
    return G


def _locals_from_world_rots(bind_world, parents, Wr):
    """Local rotations (in each joint's bind frame) giving world rotations Wr (J,3,3)."""
    bw = bind_world.astype(np.float64)
    out = np.zeros_like(Wr)
    for j in range(len(bw)):
        p = parents[j]
        Lb = bw[j][:3, :3] if p < 0 or p == j else (np.linalg.inv(bw[p]) @ bw[j])[:3, :3]
        Pw = np.eye(3) if p < 0 or p == j else Wr[p]
        out[j] = Lb.T @ Pw.T @ Wr[j]
    return out


def correction(bind_world, parents, names, scan_world=None):
    """Per-joint local rotation vectors (J,3), in each joint's bind frame, of the full (amount 1) correction.

    scan_world: (J,4,4) world joint transforms of the fitted scan pose (SOMA pose() 'transforms'), or None
    (then only the arms are corrected).
    """
    bw = bind_world.astype(np.float64)
    J = len(names)
    ix = {n: i for i, n in enumerate(names)}
    Bw = bw[:, :3, :3]
    Wr = Bw.copy()  # target world rotations; start at bind

    if scan_world is not None:
        Gs = np.asarray(scan_world, np.float64)[:, :3, :3]
        for n in TORSO:
            if n in ix:
                j = ix[n]
                d = mat_to_rotvec(Gs[j] @ Bw[j].T)  # world rotation away from bind
                Wr[j] = rotvec_to_mat([d[0], 0.0, 0.0]) @ Bw[j]  # pitch only: no lean / twist
        # clavicles: the scan's rotation relative to the chest (SOMA's bind droops them ~30 deg below a scan's
        # shoulders, which also squeezes the upper chest), averaged with the mirrored other side
        mirror = lambda r: np.array([r[0], -r[1], -r[2]])  # a world rotation reflected across x = 0
        clav = {}
        for side in ("Left", "Right"):
            sh = ix.get(f"{side}Shoulder")
            if sh is not None:
                pc = parents[sh]
                clav[side] = mat_to_rotvec((Gs[pc] @ Bw[pc].T).T @ (Gs[sh] @ Bw[sh].T))
        if len(clav) == 2:
            avg = 0.5 * (clav["Left"] + mirror(clav["Right"]))
            clav = {"Left": avg, "Right": mirror(avg)}
        # children of the torso follow their parent's correction; legs stay at their bind world orientation;
        # the upper arms keep their bind direction (the A-pose spread), whatever the clavicles do
        for j in range(J):
            p = parents[j]
            n = names[j]
            if n in TORSO or p < 0 or p == j:
                continue
            side = n[:-len("Shoulder")] if n.endswith("Shoulder") else n[:-len("Arm")] if n.endswith("Arm") else None
            if n in LEGS:
                Wr[j] = Bw[j]
            elif n.endswith("Shoulder") and side in clav:
                Wr[j] = Wr[p] @ Bw[p].T @ rotvec_to_mat(clav[side]) @ Bw[j]
            elif n.endswith("Arm") and side in clav and not n.endswith("ForeArm"):
                pc = parents[p]  # the chest
                Wr[j] = Wr[pc] @ Bw[pc].T @ Bw[j]
            else:
                Wr[j] = Wr[p] @ Bw[p].T @ Bw[j]

    # arms on the corrected torso: positions from FK of what we have so far
    G = fk(bw, parents, _locals_from_world_rots(bw, parents, Wr))
    for side in ("Left", "Right"):
        a, f, h = (ix.get(f"{side}{k}") for k in ("Arm", "ForeArm", "Hand"))
        if None in (a, f, h):
            continue
        pa, pf, ph = G[a, :3, 3], G[f, :3, 3], G[h, :3, 3]
        upper, fore = pf - pa, ph - pf
        # elbow: rotate the forearm toward the upper arm's direction, keeping a little bend
        bend = np.arccos(np.clip(upper @ fore / np.linalg.norm(upper) / np.linalg.norm(fore), -1, 1))
        keep = min(1.0, np.radians(ELBOW_BEND_DEG) / max(bend, 1e-6))
        Re = rotvec_to_mat(mat_to_rotvec(rot_between(fore, upper)) * (1 - keep))
        fore2 = Re @ fore
        # whole arm: swing about the lateral axis so shoulder -> wrist lies in the frontal plane (no z)
        arm = upper + fore2
        th = np.arctan2(arm[2], -arm[1])
        Rs = rotvec_to_mat([th, 0.0, 0.0])
        Wr[a] = Rs @ Wr[a]
        Wr[f] = Rs @ Re @ Wr[f]
        # hand and fingers ride along
        for j in range(J):
            k, chain = j, False
            while parents[k] >= 0 and parents[k] != k:
                k = parents[k]
                if k == f:
                    chain = True
                    break
            if chain:
                Wr[j] = Rs @ Re @ Wr[j]

    loc = _locals_from_world_rots(bw, parents, Wr)
    return np.stack([mat_to_rotvec(R) for R in loc])


def pose_world(bind_world, parents, names, corr, amount=DEFAULT_AMOUNT):
    """(J,4,4) world joint transforms of the display pose; feet kept at their bind position."""
    bw = bind_world.astype(np.float64)
    G = fk(bw, parents, np.stack([rotvec_to_mat(r * amount) for r in corr]))
    feet = [i for i, n in enumerate(names) if n in ("LeftFoot", "RightFoot")]
    if feet:
        d = G[feet, :3, 3].mean(0) - bw[feet, :3, 3].mean(0)
        G[:, :3, 3] -= d
    return G


SCAN_WORLD_FILE = "scan_world.npy"  # (J,4,4) fitted scan pose joints, written by fit_scan.py
LODS = ("mid", "low", "xlo")


def load_for_package(pkg_path):
    """(bind_world, parents, names, corr) for a fit package; the scan pose comes from scan_world.npy beside it."""
    pkg = np.load(pkg_path)
    names = [str(n) for n in pkg["joint_names"]]
    bw = pkg["bind_world"].astype(np.float64)
    parents = pkg["parents"].astype(int)
    sw = Path(pkg_path).parent / SCAN_WORLD_FILE
    scan_world = np.load(sw) if sw.exists() else None
    return bw, parents, names, correction(bw, parents, names, scan_world)


# ---------------------------------------------------------------- rebind: the display A-pose as the rest pose
# For clothing / animation downstream the corrected pose is the real rest pose, not a pose on top of SOMA's bind:
#   apose_bind_world (J,4,4)  joint world transforms of the display pose = the new bind
#   apose_<lod>_verts (V,3)   each LOD's rest mesh in that pose (the LOD's own weights, linear blend skinning)
#   apose_corr (J,3), apose_amount  the correction (local rotation vectors in SOMA's bind frames) and its strength
# Skin weights, topology and UVs are unchanged. A clip's joint world transforms W(t) stay what they are on SOMA's
# bind; only the skinning matrices change: W(t) @ inv(apose_bind_world) instead of W(t) @ inv(bind_world).
# The SOMA keys (bind_world, <lod>_verts) stay as they were: the fit, the viewer and the clips are defined on them.
# (A rest from the scan-pose fit, posed_mid, was measured as no better: it is the SOMA rest skinned by the scan pose
# within ~1 mm, and its LBS to the display pose strains edges about as much.)

def rebind_arrays(pkg, corr, amount=DEFAULT_AMOUNT):
    """{apose_* key: array} for a package (dict-like with joint_names, parents, bind_world, <lod>_verts/_weights)."""
    names = [str(n) for n in pkg["joint_names"]]
    bw = np.asarray(pkg["bind_world"], np.float64)
    A = pose_world(bw, np.asarray(pkg["parents"]).astype(int), names, corr, amount)
    S = (A @ np.linalg.inv(bw))[:, :3, :]  # (J,3,4) bind -> A-pose skinning matrices
    out = dict(apose_amount=np.float32(amount), apose_corr=np.asarray(corr, np.float32),
               apose_bind_world=A.astype(np.float32))
    keys = set(pkg.files) if hasattr(pkg, "files") else set(pkg)  # NpzFile or dict
    for lod in LODS:
        if f"{lod}_verts" not in keys:
            continue
        V = np.asarray(pkg[f"{lod}_verts"], np.float64)
        W = np.asarray(pkg[f"{lod}_weights"], np.float64)
        Vh = np.c_[V, np.ones(len(V))]
        out[f"apose_{lod}_verts"] = np.einsum("vj,jab,vb->va", W, S, Vh).astype(np.float32)
    return out


def write_rebind(pkg_path, amount=DEFAULT_AMOUNT, keep_mtime=True):
    """Add / refresh the apose_* keys of a package file at `amount`; no-op when they are already at that amount.

    keep_mtime: the package's time stamp marks the fit (the server compares bakes against it); this is derived data.
    """
    pkg_path = Path(pkg_path)
    with np.load(pkg_path) as z:
        pkg = {k: z[k] for k in z.files}
    sw = pkg_path.parent / SCAN_WORLD_FILE
    have_scan = sw.exists()
    if ("apose_amount" in pkg and abs(float(pkg["apose_amount"]) - amount) < 1e-6
            and bool(pkg.get("apose_from_scan", False)) == have_scan):
        return False
    _, _, _, corr = load_for_package(pkg_path)
    pkg.update(rebind_arrays(pkg, corr, amount), apose_from_scan=np.bool_(have_scan))
    st = pkg_path.stat()
    tmp = pkg_path.with_name(pkg_path.stem + ".tmp.npz")
    np.savez(tmp, **pkg)
    tmp.replace(pkg_path)
    if keep_mtime:
        import os
        os.utime(pkg_path, ns=(st.st_atime_ns, st.st_mtime_ns))
    return True
