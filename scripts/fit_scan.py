"""Fit SOMA (native identity) to a high-res scan/sculpt mesh, then add detail offsets.

Pipeline (speed-oriented):
  prep      load scan, scale to FIT_HEIGHT, drop internal faces (GPU visibility), sample -> cached on disk
  coarse    low LOD (4.5k verts): root align, batched arm/hand searches, pose, identity+scales
            GPU closest-point queries (Warp BVH), early stopping, identity cached when frozen
  refine    mid LOD pose refinement with cached identity
  detail    ICP + sparse linear solve for rest-space offsets (detail_solve.py)
The fit runs at its own size, whatever `height` is: SOMA starts at a fixed size, so the scan's size relative to it
decides which solution the coarse stages settle in. `height` only scales the result.
`run_fit(..., detail_only=True)` reuses the saved coarse result and only re-runs the detail stage.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import trimesh

from detail_solve import solve_detail
from display_pose import SCAN_WORLD_FILE
from fit_common import DEV, SomaFit, batched_chamfer, build_package, robust
from gpu_query import SurfaceQuery, outer_faces_mask


FIT_HEIGHT = 1.70  # SOMA's own height; the scan is fitted at this height times a size factor
FIT_SIZE = 1.05    # default factor (scripts/diag_height.py); the UI's "Fit size" slider has the same default


class FitStopped(Exception):
    pass


def prepare_scan(scan_path, cache_dir, height, remove_internal, n_samples=60000, log=print):
    """Load + scale scan, optionally drop internal faces; cached per (height, remove_internal)."""
    cache = Path(cache_dir) / f"scanprep_{height:.3f}_{int(remove_internal)}.npz"
    if cache.exists() and cache.stat().st_mtime >= Path(scan_path).stat().st_mtime:
        d = np.load(cache)
        log(f"scan prep loaded from cache ({len(d['faces'])} faces)")
        return {k: d[k] for k in d.files}
    t0 = time.time()
    scan = trimesh.load(scan_path, force="mesh", process=False)
    s = height / scan.extents[1]
    verts = np.asarray(scan.vertices, np.float64) * s
    faces = np.asarray(scan.faces, np.int64)
    removed = 0
    if remove_internal:
        keep = outer_faces_mask(verts, faces)
        removed = int((~keep).sum())
        faces = faces[keep]
    m = trimesh.Trimesh(verts, faces, process=False)
    pts, fid = trimesh.sample.sample_surface(m, n_samples, seed=0)
    out = dict(verts=verts.astype(np.float32), faces=faces.astype(np.int32), samples=pts.astype(np.float32),
               sample_normals=m.face_normals[fid].astype(np.float32), scale=np.float64(s),
               removed=np.int64(removed))
    np.savez(cache, **out)
    log(f"scan prep {time.time()-t0:.1f}s: {len(faces)} faces kept, {removed} internal faces removed")
    return out


def run_fit(scan_path, out, height=1.70, quality=1.0, smoothness=0.3, symmetry=0.5, face_detail=0.95,
            remove_internal=True, detail_only=False, on_progress=None, should_stop=None,
            save_previews=False, n_pts=None, face_coeffs=None, foot_match=True, detail_kw=None,
            size=FIT_SIZE):
    """Fit SOMA to `scan_path`; write params/package into `out`.

    on_progress(dict): stage, step, total, message, metrics, verts (np.float32 or None), lod ('low'|'mid')
    height       height of the result in metres; it does not influence the fit
    size         fit the scan at FIT_HEIGHT * size: another value can get a bad fit out of a wrong solution
                 (detail_only keeps the saved fit's)
    quality      scales the iteration caps of the coarse stages (early stopping usually ends sooner)
    smoothness   scales the Laplacian weight of the detail solve
    symmetry     0..1 left/right symmetry of detail offsets
    face_detail  0..1 how much scan detail the face may take (0 = keep SOMA's face)
    face_coeffs  20 MHR head coefficients (frommhr); the head is grafted before the detail stage
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    T0 = time.time()
    cap = lambda n: max(20, int(n * quality))
    plan = {} if detail_only else {"A0-root": cap(60), "A-pose": cap(150), "A2-pose": cap(100),
                                   "A3-legs": cap(100) if foot_match else 0, "B-shape": cap(300), "B2-mid": cap(80)}
    detail_kw = dict(detail_kw or {})  # dev: solve_detail overrides (rounds, match_near, ...)
    detail_rounds = detail_kw.pop("rounds", 10)
    total = sum(plan.values()) + detail_rounds
    state = {"step": 0}
    to_out = lambda: height / (FIT_HEIGHT * size)  # fit units -> metres of the result
    timings = {}

    def emit(stage, message="", metrics=None, verts=None, lod="mid"):
        print(f"[{stage}] {message}", flush=True)
        if on_progress:
            if verts is not None:
                verts = verts * np.float32(to_out())
            on_progress(dict(stage=stage, step=state["step"], total=total, message=message,
                             metrics=metrics or {}, verts=verts, lod=lod))

    def check_stop():
        if should_stop and should_stop():
            raise FitStopped()

    # ---------------------------------------------------------------- prep
    t = time.time()
    emit("load", "preparing scan")
    sc = prepare_scan(scan_path, out, FIT_HEIGHT, remove_internal, log=lambda m: emit("load", m))
    s = float(sc["scale"]) * height / FIT_HEIGHT
    emit("load", f"scan scale {s:.4f}", metrics={"scan_scale": s})
    sample_n = torch.from_numpy(sc["sample_normals"]).to(DEV)
    scan_q = samples = pts = None

    def set_size(f):
        """Work on the scan at FIT_HEIGHT * f."""
        nonlocal size, scan_q, samples, pts
        size = float(f)
        scan_q = SurfaceQuery(sc["verts"] * np.float32(f), sc["faces"])
        pts = sc["samples"] * np.float32(f)
        samples = torch.from_numpy(pts).to(DEV)

    set_size(size)
    emit("load", "loading SOMA model (cached after first run)")
    fit = SomaFit(lods=("low", "mid"))
    timings["prep"] = time.time() - t

    def make_model_query(lod, verts):
        ld = fit.lod[lod]
        fm = ld.data_mask[ld.faces].all(1)
        return SurfaceQuery(verts.detach(), ld.faces[fm]), ld.faces[fm]

    arm_targets = {}  # side -> scan points not explained by torso/legs on that side (set by arm search)

    def arm_term(v, lod):
        """Part-aware matching: arm/hand verts <-> that side's arm scan points (keeps hands off the thighs)."""
        tot = 0.0
        for side, sp_ in arm_targets.items():
            av = v[fit.arm_vertex_ids(side, lod)]
            d = torch.cdist(av, sp_)
            tot = tot + d.min(1).values.mean() + d.min(0).values.mean()
        return tot

    foot_targets = {}  # side -> scan points near the floor on that side (soles / feet)

    def foot_term(v, lod):
        """Foot verts <-> that side's lowest scan points. Without it, long (stylised) legs fit with the
        model's feet at the scan's ankles: sliding along a limb barely changes closest-point distances."""
        tot = 0.0
        for side, sp_ in foot_targets.items():
            fv = v[fit.foot_vertex_ids(side, lod)]
            d = torch.cdist(fv, sp_)
            tot = tot + d.min(1).values.mean() + d.min(0).values.mean()
        return tot

    def run(stage, params, max_iters, lod="low", identity="cached", regs=None, delta=0.02, n_cov=20000,
            w_arm=0.0, w_foot=0.0):
        """Adam on GPU point-to-surface distances; stops early when the loss plateaus."""
        t1 = time.time()
        opt = torch.optim.Adam(params)
        mq = None
        dm = fit.lod[lod].data_mask
        sub = samples[torch.randperm(len(samples), device=DEV)[:n_cov]]
        hist = []
        start_step = state["step"]
        mm = to_out() * 1000
        for it in range(max_iters):
            check_stop()
            opt.zero_grad()
            v, _ = fit.posed(lod=lod, identity=identity)
            vm = v[dm]
            cp, _, _, _ = scan_q.closest(vm)
            d_fwd = (vm - cp).norm(dim=1)
            if mq is None:
                mq, _ = make_model_query(lod, v)
            else:
                mq.refit(v)
            p, ok, _, _ = mq.closest_on_verts(sub, v)
            d_bwd = (p - sub).norm(dim=1)[ok]
            loss = robust(d_fwd, delta) + robust(d_bwd, delta) + fit.reg_terms(**(regs or {}))
            if w_arm and arm_targets:
                loss = loss + w_arm * arm_term(v, lod)
            if w_foot and foot_targets:
                loss = loss + w_foot * foot_term(v, lod)
            loss.backward()
            opt.step()
            state["step"] += 1
            hist.append(loss.item())
            done = it >= 30 and it % 10 == 0 and (hist[-21] - hist[-1]) < 1e-3 * hist[-21]
            if it % 10 == 0 or it == max_iters - 1 or done:
                m = {"loss": hist[-1], "fwd_mm": d_fwd.mean().item() * mm, "bwd_mm": d_bwd.mean().item() * mm}
                emit(stage, f"{it+1}/{max_iters} fit {m['fwd_mm']:.1f}mm cover {m['bwd_mm']:.1f}mm",
                     metrics=m, verts=v.detach().cpu().numpy().astype(np.float32), lod=lod)
            if done:
                break
        state["step"] = start_step + max_iters
        timings[stage] = time.time() - t1
        emit(stage, f"done in {timings[stage]:.1f}s ({it+1} iters)")

    PARAMS = ("betas", "scales", "log_gs", "pose", "transl")

    if detail_only:
        ck = dict(np.load(out / "coarse.npz"))
        if "size" in ck:
            set_size(ck["size"])
        elif (out / "params.npz").exists():  # older fits ran at the height asked for
            set_size(float(np.load(out / "params.npz")["scan_scale"]) / float(sc["scale"]))
        else:
            set_size(height / FIT_HEIGHT)
        if "size" not in ck:  # params.npz is about to change
            np.savez(out / "coarse.npz", **ck, size=size)
        with torch.no_grad():
            for k in PARAMS:
                getattr(fit, k).copy_(torch.from_numpy(ck[k]).to(DEV))
        emit("load", "loaded coarse fit (detail-only rerun)")
    else:
        # ------------------------------------------------------------ init
        t = time.time()
        for side in ("Left", "Right"):
            fit.set_joint(f"{side}Arm", fit.find_down_axis(f"{side}Arm", f"{side}Hand", 1.25, lod="low"))
        fit.cache_identity("low")
        with torch.no_grad():
            v0, _ = fit.posed(lod="low", identity="cached")
            fit.transl += torch.from_numpy((pts.min(0) + pts.max(0)) / 2).float().to(DEV) - (v0.min(0)[0] + v0.max(0)[0]) / 2
            v0, _ = fit.posed(lod="low", identity="cached")
        emit("init", "initial placement", verts=v0.cpu().numpy().astype(np.float32), lod="low")
        run("A0-root", [{"params": [fit.transl], "lr": 5e-3}], plan["A0-root"], delta=1.0)

        if foot_match:
            # feet = scan points in the bottom 5% of the height, split left/right of the root
            cx = fit.transl[0, 0].item()
            low = pts[:, 1] < pts[:, 1].min() + 0.05 * FIT_HEIGHT * size
            for side, sgn in (("Left", 1), ("Right", -1)):
                sel = low & ((pts[:, 0] - cx) * sgn > 0)
                if sel.sum() >= 50:
                    fp = samples[torch.from_numpy(sel).to(DEV)]
                    foot_targets[side] = fp[torch.randperm(len(fp), device=DEV)[:2000]]
            emit("init", f"feet: {', '.join(f'{k} {len(v_)} pts' for k, v_ in foot_targets.items()) or 'not found'}")

        # ------------------------------------------------------------ batched arm / hand searches
        t = time.time()
        center_x = fit.transl[0, 0].item()
        with torch.no_grad():
            v_t, _ = fit.posed(lod="low", identity="cached")
        arm_ids = torch.cat([fit.arm_vertex_ids("Left", "low"), fit.arm_vertex_ids("Right", "low")])
        non_arm = torch.ones(len(v_t), dtype=torch.bool, device=DEV)
        non_arm[arm_ids] = False
        # assign every scan point to the nearest body part of the rough (arms-down) model: arm points are
        # those closer to an arm than to torso/legs/head and not already explained by the body
        d_body = torch.cdist(samples, v_t[non_arm]).min(1).values
        d_arm = {s_: torch.cdist(samples, v_t[fit.arm_vertex_ids(s_, "low")]).min(1).values for s_ in ("Left", "Right")}
        for side in ("Left", "Right"):
            check_stop()
            own = (d_arm[side] < d_body) | ((d_body > 0.025) & (d_arm[side] < 0.15))
            other = "Right" if side == "Left" else "Left"
            own &= d_arm[side] <= d_arm[other]
            sel = own.cpu().numpy() & ((pts[:, 0] - center_x) * (1 if side == "Left" else -1) > 0.08)
            sp_ = samples[torch.from_numpy(sel).to(DEV)]
            if len(sp_) < 50:
                sp_ = samples
            sp_ = sp_[torch.randperm(len(sp_), device=DEV)[:4000]]
            if len(sp_) < len(samples):
                arm_targets[side] = sp_
            down = fit.pose[0, fit.names.index(f"{side}Arm")].detach().cpu().numpy()
            fit.grid_arm(side, lambda av: batched_chamfer(av, sp_), down, lod="low")
            with torch.no_grad():
                v, _ = fit.posed(lod="low", identity="cached")
            emit("arm-search", f"{side} arm placed", verts=v.cpu().numpy().astype(np.float32), lod="low")
        timings["arm-search"] = time.time() - t
        if save_previews:
            from viz import save_views
            with torch.no_grad():
                v, _ = fit.posed(lod="low", identity="cached")
            lay = [(pts[::3], None, (200, 200, 200)), (v.cpu().numpy(), None, (60, 60, 220))]
            lay += [(sp_.cpu().numpy(), None, (230, 40, 40)) for sp_ in arm_targets.values()]
            save_views(out / "01_armsearch.png", lay)

        run("A-pose", [{"params": [fit.transl], "lr": 5e-3}, {"params": [fit.pose], "lr": 1e-2}],
            plan["A-pose"], delta=1.0, w_arm=0.5, w_foot=0.5)

        t = time.time()
        for side in ("Left", "Right"):
            check_stop()
            with torch.no_grad():
                v, _ = fit.posed(lod="low", identity="cached")
            c = v[fit.hand_vertex_ids(side, "low")].mean(0)
            near = samples[(samples - c).norm(dim=1) < 0.12]
            if len(near) < 20:
                continue
            near = near[torch.randperm(len(near), device=DEV)[:3000]]
            fit.search_hand_orientation(side, lambda hv: batched_chamfer(hv, near), lod="low")
        timings["hand-search"] = time.time() - t
        emit("hand-search", f"hands oriented in {timings['hand-search']:.1f}s")

        run("A2-pose", [{"params": [fit.transl], "lr": 2e-3}, {"params": [fit.pose], "lr": 1e-2}],
            plan["A2-pose"], delta=1.0, w_arm=0.5, w_foot=0.5)
        if foot_targets:
            # bone lengths (not body shape) reach for the feet first: betas would make long legs fat too
            run("A3-legs", [{"params": [fit.transl], "lr": 2e-3}, {"params": [fit.pose], "lr": 1e-2},
                            {"params": [fit.scales], "lr": 5e-3}, {"params": [fit.log_gs], "lr": 5e-3}],
                plan["A3-legs"], identity="update", w_arm=0.2, w_foot=0.5)
        run("B-shape", [{"params": [fit.transl], "lr": 2e-3}, {"params": [fit.pose], "lr": 1e-2},
                        {"params": [fit.betas], "lr": 5e-2}, {"params": [fit.scales], "lr": 5e-3},
                        {"params": [fit.log_gs], "lr": 5e-3}], plan["B-shape"], identity="update", w_arm=0.2,
            w_foot=0.1)
        # ------------------------------------------------------------ mid-LOD pose refinement
        fit.cache_identity("mid")
        run("B2-mid", [{"params": [fit.transl], "lr": 1e-3}, {"params": [fit.pose], "lr": 3e-3}],
            plan["B2-mid"], lod="mid", w_arm=0.2, w_foot=0.2)
        np.savez(out / "coarse.npz", **{k: getattr(fit, k).detach().cpu().numpy()
                                         for k in PARAMS}, size=size)

    # ---------------------------------------------------------------- detail (ICP + linear solve)
    check_stop()
    fit.cache_identity("mid")
    if face_coeffs is not None:
        from face_graft import graft_head
        g = graft_head(fit, face_coeffs)
        with torch.no_grad():
            v, _ = fit.posed(lod="mid", identity="cached")
        emit("face", f"head from image grafted: scale {g['scale']:.3f}, moved {g['mean_mm']:.1f}mm mean "
                     f"/ {g['max_mm']:.1f}mm max" + (f", {g['clipped']} coefficients clipped" if g["clipped"] else ""),
             verts=v.cpu().numpy().astype(np.float32))
    base_step = state["step"]

    def on_round(r, n, m, verts):
        state["step"] = base_step + r + 1
        m = dict(m, fwd_mm=m["fwd_mm"] * to_out(), bwd_mm=m["bwd_mm"] * to_out())
        emit("C-detail", f"round {r+1}/{n} fit {m['fwd_mm']:.1f}mm cover {m['bwd_mm']:.1f}mm "
                         f"matched {m['matched']*100:.0f}%", metrics=m, verts=verts)

    D, posed, dstats = solve_detail(fit, scan_q, samples, sample_n, smoothness=smoothness, symmetry=symmetry,
                                    face_detail=face_detail, rounds=detail_rounds, on_round=on_round, **detail_kw,
                                    should_stop=should_stop)
    timings["C-detail"] = dstats["total_s"]
    emit("C-detail", f"done in {dstats['total_s']:.1f}s (factorisation {dstats['factor_s']:.1f}s)")

    # ---------------------------------------------------------------- to the height asked for
    k = to_out()
    base = fit._base_rest["mid"] * k  # may hold the grafted head, which the parameters don't
    with torch.no_grad():
        fit.log_gs += float(np.log(k))
        fit.transl *= k
        D, posed = D * k, posed * k
        fit._prepare("mid")
    fit._base_rest["mid"] = base
    set_size(height / FIT_HEIGHT)

    # ---------------------------------------------------------------- save
    t = time.time()
    emit("save", "writing results")
    with torch.no_grad():
        fit.offsets.copy_(D)
        rest = fit.rest(lod="mid", identity="cached", offsets=D).cpu().numpy()
    vC = posed.cpu().numpy()
    faces = fit.faces.cpu().numpy()
    trimesh.Trimesh(vC, faces, process=False).export(out / "fit_posed.obj")
    trimesh.Trimesh(rest, faces, process=False).export(out / "fit_rest.obj")
    cp, _, _, _ = scan_q.closest(posed[fit.data_mask])
    d = (posed[fit.data_mask] - cp).norm(dim=1).cpu().numpy()
    # signed distance of every vertex to the scan (+: fit outside the scan), NaN where it isn't fitted to it
    # (hands / inner geometry) or nothing was found: the viewer's distance colours
    cpa, cna, fa, _ = scan_q.closest(posed)
    sd = ((posed - cpa) * cna).sum(1).sign() * (posed - cpa).norm(dim=1)
    sd[~fit.data_mask | (fa < 0) | (fit.free < 0.5)] = float("nan")
    np.save(out / "dist.npy", sd.detach().cpu().numpy().astype(np.float32))
    stats = {"mean_mm": float(d.mean() * 1000), "p95_mm": float(np.percentile(d, 95) * 1000),
             "max_mm": float(d.max() * 1000)}
    if save_previews:
        from viz import mesh_layer, save_views
        save_views(out / "02_detail.png", [(pts[::2], sc["sample_normals"][::2], (200, 200, 200)),
                                           mesh_layer(vC, faces, (220, 60, 60), 60000)])
        save_views(out / "04_rest.png", [mesh_layer(rest, faces, (225, 190, 170))])
    np.savez(out / "params.npz", betas=fit.betas.detach().cpu().numpy(), scales=fit.scales.detach().cpu().numpy(),
             log_gs=fit.log_gs.detach().cpu().numpy(), pose=(fit.pose * fit.pose_mask).detach().cpu().numpy(),
             transl=fit.transl.detach().cpu().numpy(), offsets=D.cpu().numpy(), scan_scale=s)
    np.save(out / SCAN_WORLD_FILE, fit.joint_world("mid"))  # the scan's posture, for the display A-pose
    build_package(fit, out / "package.npz", rest=rest, extra=dict(posed_mid=vC.astype(np.float32)))
    timings["save"] = time.time() - t
    timings["total"] = time.time() - T0
    (out / "timings.json").write_text(json.dumps(timings, indent=1))
    emit("done", f"model->scan mean {stats['mean_mm']:.2f}mm p95 {stats['p95_mm']:.2f}mm  "
                 f"total {timings['total']:.1f}s", metrics=stats, verts=vC.astype(np.float32))
    print("timings:", {k: round(v, 1) for k, v in timings.items()})
    return dict(faces=faces.astype(np.int32), posed=vC.astype(np.float32), rest=rest.astype(np.float32),
                scan_scale=s, stats=stats, timings=timings)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scan")
    ap.add_argument("--out", default="out/scan")
    ap.add_argument("--height", type=float, default=1.70)
    ap.add_argument("--size", type=float, default=FIT_SIZE, help="fit at this x FIT_HEIGHT; try others if a fit is bad")
    ap.add_argument("--quality", type=float, default=1.0)
    ap.add_argument("--smoothness", type=float, default=0.3)
    ap.add_argument("--symmetry", type=float, default=0.5)
    ap.add_argument("--face_detail", type=float, default=0.95)
    ap.add_argument("--keep_internal", action="store_true")
    ap.add_argument("--detail_only", action="store_true")
    ap.add_argument("--previews", action="store_true")
    ap.add_argument("--face_json", help="face_reader.py output: graft its head")
    ap.add_argument("--detail_kw", help="dev: JSON of solve_detail overrides, e.g. {\"rounds\": 20}")
    ap.add_argument("--no_foot", action="store_true", help="disable foot matching")
    a = ap.parse_args()
    fc = json.loads(Path(a.face_json).read_text())["mhr_head"] if a.face_json else None
    run_fit(a.scan, a.out, a.height, a.quality, a.smoothness, a.symmetry, a.face_detail,
            not a.keep_internal, a.detail_only, save_previews=a.previews, face_coeffs=fc,
            foot_match=not a.no_foot, size=a.size, detail_kw=json.loads(a.detail_kw) if a.detail_kw else None)
