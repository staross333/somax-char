"""Detail stage as a few ICP rounds of a sparse linear least-squares solve.

Unknown: rest-space per-vertex offsets D (V x 3) on the mid mesh. Posing is linear in the rest
shape for LBS, so posed = v0 + A_i D_i with A_i the per-vertex skinning Jacobian.

Each round:
  targets  - closest point on the (outer) scan surface for every vertex, rejecting back-facing
             matches, blended with a coverage pull from scan samples onto the model surface
  solve    - min  sum w_i |D_i - r_i|^2                     (data, r_i = target in rest space)
                  + l_lap  * sum lw_i |(L D)_i|^2              (smoothness, stiffer on the face)
                  + l_sym  * |D - mirror(D)|^2                 (left/right symmetry)
                  + sum m_i |D_i|^2                            (face shrink toward SOMA face)
                  + pin * (1-free_i) |D_i|^2                   (hands / inner geometry fixed)
The system matrix does not depend on the targets, so it is factorised once (x and y/z differ only
in the mirror sign) and each round is two back-substitutions.
"""
import time

import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse.linalg import factorized

from fit_common import DEV, vertex_normals
from gpu_query import SurfaceQuery, bary


def solve_detail(fit, scan_q: SurfaceQuery, scan_samples, scan_sample_normals, *, smoothness=1.0,
                 symmetry=0.5, face_detail=0.3, rounds=10, max_move=0.03, prox=0.3,
                 match_far=0.05, match_near=0.015, on_round=None, should_stop=None, debug_vertex=None):
    t0 = time.time()
    V = fit.V
    faces = fit.faces
    v0, A = fit.skin_jacobian("mid")
    Ainv = torch.linalg.inv(A)

    free = fit.free.detach().cpu().numpy().astype(np.float64)
    data_mask = fit.data_mask.cpu().numpy()
    head = fit.head_mask().detach().cpu().numpy().astype(np.float64)
    w_data = free * data_mask
    pin = 1e4 * (1.0 - free)
    mag = 5.0 * head * (1.0 - face_detail)
    lap_w = 1.0 + head * 15.0 * (1.0 - face_detail)
    l_lap = 20.0 * smoothness
    l_sym = 10.0 * symmetry

    Lt = fit.lap.coalesce()
    idx = Lt.indices().cpu().numpy()
    L = sp.csr_matrix((Lt.values().cpu().numpy().astype(np.float64), (idx[0], idx[1])), shape=(V, V))
    mirror = fit.mirror.cpu().numpy()
    P = sp.csr_matrix((np.ones(V), (np.arange(V), mirror)), shape=(V, V))
    I = sp.identity(V, format="csr")
    # prox: proximal term |D - D_prev|^2 -> each round is a damped step that provably settles
    base = sp.diags(w_data + pin + mag + prox) + l_lap * (L.T @ sp.diags(lap_w) @ L)
    S_x = I + P   # x offsets mirror with a sign flip:  D_x[i] = -D_x[m(i)]
    S_yz = I - P  # y/z offsets mirror directly:        D_y[i] =  D_y[m(i)]
    solve_x = factorized((base + l_sym * (S_x.T @ S_x)).tocsc())
    solve_yz = factorized((base + l_sym * (S_yz.T @ S_yz)).tocsc())
    t_fact = time.time() - t0

    # model surface query (exclude inner eye/mouth faces so coverage doesn't land inside)
    fmask = fit.data_mask[faces].all(1)
    model_q = SurfaceQuery(v0, faces[fmask])
    fdata = faces[fmask]

    D = torch.zeros(V, 3, device=DEV)
    wd_t = torch.from_numpy(w_data).float().to(DEV)
    dm = fit.data_mask
    stats = {}
    best = (float("inf"), D, -1)

    def score(Dc):
        """Unbiased quality: mean distance of all data vertices to the scan surface."""
        vc = (v0 + torch.einsum("vij,vj->vi", A, Dc))[dm]
        cpc, _, _, _ = scan_q.closest(vc)
        return float((vc - cpc).norm(dim=1).mean())

    for r in range(rounds):
        if should_stop and should_stop():
            break
        # matching radius shrinks over the rounds: late rounds ignore far / ambiguous surfaces
        radius = match_far * (match_near / match_far) ** (r / max(1, rounds - 1))
        v = v0 + torch.einsum("vij,vj->vi", A, D)
        vn = vertex_normals(v, faces)
        # forward: vertex -> scan surface, reject back-facing / far matches
        cp, cn, f, _ = scan_q.closest(v)
        disp = cp - v
        dist = disp.norm(dim=1)
        ok = (f >= 0) & ((vn * cn).sum(1) > 0.3) & (dist < radius)
        disp = disp * (dist.clamp(min=1e-9).clamp(max=max_move) / dist.clamp(min=1e-9))[:, None]
        # coverage: scan samples -> model surface, splat the pull onto the triangle's vertices
        model_q.refit(v)
        _, mn, mf, muv = model_q.closest(scan_samples)
        tri = fdata[mf.clamp(min=0)]
        bw = bary(muv)
        mp = (v[tri] * bw[..., None]).sum(1)
        sd = scan_samples - mp
        sdist = sd.norm(dim=1)
        sok = (mf >= 0) & ((mn * scan_sample_normals).sum(1) > 0.3) & (sdist < radius)
        bw = bw * sok[:, None]
        cov_w = torch.zeros(V, device=DEV).index_add_(0, tri.reshape(-1), bw.reshape(-1))
        cov_d = torch.zeros(V, 3, device=DEV).index_add_(0, tri.reshape(-1), (bw[..., None] * sd[:, None, :]).reshape(-1, 3))
        cov_d = cov_d / cov_w.clamp(min=1e-6)[:, None]
        cw = cov_w.clamp(max=1.0) * 0.5
        fw = ok.float()
        tgt = (disp * fw[:, None] + cov_d * cw[:, None]) / (fw + cw).clamp(min=1e-6)[:, None]
        # rest-space target for D
        R = D + torch.einsum("vij,vj->vi", Ainv, tgt)
        rhs = (wd_t[:, None] * R + prox * D).double().cpu().numpy()
        Dn = np.stack([solve_x(rhs[:, 0]), solve_yz(rhs[:, 1]), solve_yz(rhs[:, 2])], 1)
        if debug_vertex is not None:
            i = debug_vertex
            print(f"  dbg r{r}: ok={bool(ok[i])} dist={float(dist[i])*1e3:.1f} tgt={np.round(tgt[i].cpu().numpy()*1e3,1)} "
                  f"D={np.round(D[i].cpu().numpy()*1e3,1)} R={np.round(R[i].cpu().numpy()*1e3,1)} "
                  f"rhs={np.round(rhs[i]*1e3,1)} Dn={np.round(Dn[i]*1e3,1)} w={w_data[i]:.2f} pin={pin[i]:.1f}")
        D = torch.from_numpy(Dn).float().to(DEV)
        sc = score(D)
        if sc < best[0]:
            best = (sc, D, r)
        stats = {"fwd_mm": sc * 1000, "bwd_mm": float(sdist[sok].mean() * 1000) if sok.any() else 0.0,
                 "matched": float(ok.float().mean())}
        if on_round:
            on_round(r, rounds, stats, (v0 + torch.einsum("vij,vj->vi", A, D)).cpu().numpy().astype(np.float32))
    D = best[1]
    stats["best_round"] = best[2] + 1
    stats["fwd_mm"] = best[0] * 1000
    stats["factor_s"] = t_fact
    stats["total_s"] = time.time() - t0
    return D, v0 + torch.einsum("vij,vj->vi", A, D), stats
