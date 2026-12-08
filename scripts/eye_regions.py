"""Where the eyes are on the fitted mesh and on the scan.

eye_frames(verts, tris, bag_ids)       per eye: centre, forward axis, radius of the fit's lid-margin loop
scan_eyeball_faces(sv, sf, frames)     mask of scan faces on the scan's eyeball (what shows between the lids)

The scan's eyeball is found from shape alone: grown from the front-most point on the eye's axis over
surface that isn't concave, it stops at the groove where the lids meet the eye.
"""
import numpy as np
import scipy.sparse as sp
import trimesh
from scipy.sparse.csgraph import connected_components


def eye_frames(verts, tris, bag_ids):
    """[(centre, fwd, R)] for the two eyes from the inner eye bags and the margin vertices around them."""
    V = len(verts)
    bag = np.zeros(V, bool)
    bag[bag_ids] = True
    fb = tris[bag[tris].any(1) & ~bag[tris].all(1)]
    rim_all = np.unique(fb[~bag[fb]])
    mid_x = verts[rim_all, 0].mean()
    out = []
    for sign in (1, -1):
        rim = rim_all[(verts[rim_all, 0] - mid_x) * sign > 0]
        bc = verts[bag & ((verts[:, 0] - mid_x) * sign > 0)].mean(0)
        c = verts[rim].mean(0)
        _, _, Vt = np.linalg.svd(verts[rim] - c)
        fwd = Vt[2] * np.sign(Vt[2] @ (c - bc))  # normal of the loop, away from the socket
        e1, e2 = Vt[0], np.cross(fwd, Vt[0])
        rel = verts[rim] - c
        a, b = rel @ e1, rel @ e2
        c = c + e1 * (a.min() + a.max()) / 2 + e2 * (b.min() + b.max()) / 2  # middle of the loop's extent
        rel = verts[rim] - c
        R = float(np.hypot(rel @ e1, rel @ e2).max())
        out.append((c, fwd, R))
    return out


def scan_eyeball_faces(sv, sf, frames, thr=0.3, grow=0):
    """Boolean mask over sf: faces on the scan's eyeballs. sv must be welded (no seam duplicates).

    thr: surface counts as concave (a growth stop) above thr * the patch's 95th-percentile concavity
    grow: rings added around the grown patch afterwards"""
    mask = np.zeros(len(sf), bool)
    for c, fwd, R in frames:
        near = np.linalg.norm(sv - c, axis=1) < 2.5 * R
        fm = near[sf].all(1)
        if fm.sum() < 100:
            continue
        m = trimesh.Trimesh(sv, sf[fm], process=False)
        used = np.zeros(len(sv), bool)
        used[np.unique(m.faces)] = True
        n = m.vertex_normals
        e = m.edges_unique
        A1 = sp.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                           shape=(len(sv), len(sv))).tocsr()
        # concavity: 2-ring neighbour average in front of the vertex, relative to the 2-ring spread
        A = A1 + A1 @ A1
        A.data[:] = 1
        A.setdiag(0)
        A.eliminate_zeros()
        deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
        avg = (A @ sv) / deg[:, None]
        spread = np.sqrt(np.clip((A @ (sv ** 2).sum(1)) / deg - (avg ** 2).sum(1), 1e-12, None))
        conc = ((avg - sv) * n).sum(1) / spread
        rs = sv - c
        axial = rs @ fwd
        srad = np.linalg.norm(rs - axial[:, None] * fwd, axis=1)
        front = used & (n @ fwd > 0.0) & (srad < 1.8 * R)
        if front.sum() < 50:
            continue
        allowed = front & (conc < thr * np.percentile(conc[front], 95))
        seeds = np.where(allowed & (srad < 0.3 * R))[0]
        if not len(seeds):
            continue
        seed = seeds[np.argmax(axial[seeds])]
        sub = np.where(allowed)[0]
        _, lab = connected_components(A1[sub][:, sub], directed=False)
        region = np.zeros(len(sv), bool)
        region[sub[lab == lab[np.searchsorted(sub, seed)]]] = True
        for _ in range(grow):
            region |= (A1 @ region.astype(float) > 0) & front
        if (srad[region] > 1.6 * R).any():  # leaked past the lids: don't trust it
            print(f"  scan eyeball: region leaked ({int(region.sum())} verts), skipped")
            continue
        mask |= region[sf].all(1)
    return mask
