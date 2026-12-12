"""Shared SOMA-X fitting utilities: model wrapper, losses, LOD transfer, export package."""
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from soma import SOMALayer
from soma.body.soma import _dense_skinning_weights
from soma.io import load_lod_rigs_from_usd

DEV = "cuda" if torch.cuda.is_available() else "cpu"

# Major joints we let the optimizer articulate (fingers stay at rest).
POSE_JOINTS = [
    "Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head",
    "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
    "RightShoulder", "RightArm", "RightForeArm", "RightHand",
    "LeftLeg", "LeftShin", "LeftFoot", "RightLeg", "RightShin", "RightFoot",
]

# Layers are expensive to build (~10 s); keep them for the life of the process (web server).
_LAYER_CACHE: dict[str, SOMALayer] = {}


def get_layer(lod: str) -> SOMALayer:
    if lod not in _LAYER_CACHE:
        _LAYER_CACHE[lod] = SOMALayer(identity_model_type="soma", device=DEV, lod=lod,
                                      correctives_model_path=None)
    return _LAYER_CACHE[lod]


def uniform_laplacian(faces, V):
    f = faces
    e = torch.cat([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = torch.unique(torch.cat([e, e.flip(1)]), dim=0)
    deg = torch.zeros(V, device=f.device).index_add_(0, e[:, 0], torch.ones(len(e), device=f.device))
    vals = torch.cat([-1.0 / deg[e[:, 0]], torch.ones(V, device=f.device)])
    idx = torch.cat([e.T, torch.arange(V, device=f.device).repeat(2, 1)], 1)
    return torch.sparse_coo_tensor(idx, vals, (V, V)).coalesce()


class LodData:
    """Per-LOD topology helpers (faces, vertex masks)."""

    def __init__(self, layer: SOMALayer, lod: str):
        self.layer = layer
        self.lod = lod
        self.faces = layer.faces.long()
        self.V = layer.bind_shape.shape[0]
        rd = layer._mid_rig_data
        inner_mid = np.concatenate([rd["segment_eye_bags"], rd["segment_mouth_bag"]])
        if lod == "mid":
            inner = torch.from_numpy(inner_mid).long().to(DEV)
        else:  # low: strict subset of mid
            inv = torch.full((rd["bind_shape"].shape[0],), -1, dtype=torch.long, device=DEV)
            inv[layer.nv_lod_mid_to_low] = torch.arange(self.V, device=DEV)
            inner = inv[torch.from_numpy(inner_mid).long().to(DEV)]
            inner = inner[inner >= 0]
        self.data_mask = torch.ones(self.V, dtype=torch.bool, device=DEV)
        self.data_mask[inner] = False
        self.weights = layer.public_skinning_weights()
        self.joint_names = list(layer.public_joint_names)

    def ids_for(self, pred, thresh=0.5):
        cols = [i for i, n in enumerate(self.joint_names) if pred(n)]
        return torch.nonzero(self.weights[:, cols].sum(1) > thresh).squeeze(1)

    def weight_sum(self, pred):
        cols = [i for i, n in enumerate(self.joint_names) if pred(n)]
        return self.weights[:, cols].sum(1).clamp(0, 1)


class SomaFit:
    """Fitting parameters shared by one or more SOMA LOD layers.

    Identity (betas/scales/global scale) can be frozen: `cache_identity(lod)` evaluates the
    identity once and `posed(..., identity="cached")` reuses it, skipping the identity model +
    skeleton refit on every iteration.
    """

    def __init__(self, lods=("mid",)):
        self.layers = {lod: get_layer(lod) for lod in lods}
        if "mid" not in self.layers:
            self.layers["mid"] = get_layer("mid")
        self.lod = {lod: LodData(L, lod) for lod, L in self.layers.items()}
        self.layer = self.layers["mid"]
        mid = self.lod["mid"]
        self.names = list(self.layer.public_joint_names)[1:]
        self.V = mid.V
        self.faces = mid.faces
        self.K = self.layer.num_shape_components
        self.S = self.layer.num_scale_params
        rd = self.layer._mid_rig_data
        self.mirror = torch.from_numpy(rd["mirror_vert_indices"]).long().to(DEV)
        self.data_mask = mid.data_mask
        hand_w = mid.weight_sum(lambda n: "Hand" in n)
        self.free = mid.data_mask.float() * (1.0 - hand_w)  # offset freedom (0 on hands/inner)
        self.lap = uniform_laplacian(self.faces, self.V)
        self.betas = torch.zeros(1, self.K, device=DEV, requires_grad=True)
        self.scales = torch.ones(1, self.S, device=DEV, requires_grad=True)
        self.log_gs = torch.zeros(1, device=DEV, requires_grad=True)
        self.pose = torch.zeros(1, 77, 3, device=DEV, requires_grad=True)
        self.transl = torch.zeros(1, 3, device=DEV, requires_grad=True)
        self.offsets = torch.zeros(self.V, 3, device=DEV, requires_grad=True)
        pm = torch.zeros(77, 1, device=DEV)
        for n in POSE_JOINTS:
            pm[self.names.index(n)] = 1
        self.pose_mask = pm
        self._base_rest = {}

    # ------------------------------------------------------------------ evaluation
    def eff_offsets(self, symmetric=False):
        d = self.offsets * self.free[:, None]
        if symmetric:
            dm = d[self.mirror] * torch.tensor([-1.0, 1.0, 1.0], device=DEV)
            d = 0.5 * (d + dm)
        return d

    def _prepare(self, lod):
        L = self.layers[lod]
        L.prepare_identity(self.betas, self.scales, global_scale=self.log_gs.exp())
        return L

    def cache_identity(self, lod="mid"):
        """Evaluate identity once (no grad) and reuse it for subsequent `identity='cached'` calls."""
        with torch.no_grad():
            L = self._prepare(lod)
            self._base_rest[lod] = L._cached_rest_shape.detach().clone()

    def rest(self, use_offsets=False, symmetric=False, lod="mid", identity="update", offsets=None):
        """Rest (bind-pose) vertices of the current identity, optionally with offsets (mid only)."""
        L = self.layers[lod]
        if identity == "update" or lod not in self._base_rest:
            self._prepare(lod)
            base = L._cached_rest_shape
        else:
            base = self._base_rest[lod]
        if offsets is not None:
            base = base + offsets[None]
        elif use_offsets:
            base = base + self.eff_offsets(symmetric)[None]
        L._cached_rest_shape = base
        return base[0]

    def posed(self, use_offsets=False, symmetric=False, lod="mid", identity="update", offsets=None):
        self.rest(use_offsets, symmetric, lod, identity, offsets)
        p = self.pose * self.pose_mask
        out = self.layers[lod].pose(p, transl=self.transl, apply_correctives=False)
        return out.vertices[0], out.joints[0]

    def joint_world(self, lod="mid"):
        """(78,4,4) world transforms of the public joints in the current pose, for the prepared identity."""
        with torch.no_grad():
            out = self.layers[lod].pose(self.pose * self.pose_mask, transl=self.transl, apply_correctives=False,
                                        fk_only=True)
        return out.transforms[0].cpu().numpy().astype(np.float64)

    def pose_batch(self, poses, lod="low"):
        """Evaluate a batch of poses (B,77,3) for the cached identity of `lod` -> (B,V,3)."""
        L = self.layers[lod]
        if lod not in self._base_rest:
            self.cache_identity(lod)
        L._cached_rest_shape = self._base_rest[lod]
        with torch.no_grad():
            out = L.pose(poses * self.pose_mask, transl=self.transl.detach().expand(len(poses), -1),
                         apply_correctives=False)
        return out.vertices

    def skin_jacobian(self, lod="mid"):
        """Per-vertex 3x3 linear map A_i with posed = A_i @ rest_i + t_i (LBS is linear in rest positions)."""
        with torch.no_grad():
            base = self._base_rest[lod]
            L = self.layers[lod]
            p = (self.pose * self.pose_mask).detach().repeat(4, 1, 1)
            eps = 0.01
            rests = torch.cat([base, base + torch.tensor([eps, 0, 0], device=DEV),
                               base + torch.tensor([0, eps, 0], device=DEV), base + torch.tensor([0, 0, eps], device=DEV)])
            L._cached_rest_shape = rests
            bt = L._cached_bind_transforms_world
            L._cached_bind_transforms_world = bt.expand(4, -1, -1, -1) if bt.shape[0] == 1 else bt
            out = L.pose(p, transl=self.transl.detach().expand(4, -1), apply_correctives=False).vertices
            L._cached_bind_transforms_world = bt
            L._cached_rest_shape = base
            A = torch.stack([(out[1] - out[0]) / eps, (out[2] - out[0]) / eps, (out[3] - out[0]) / eps], -1)
            return out[0], A  # posed rest (V,3), A (V,3,3) columns = d posed / d rest_xyz

    # ------------------------------------------------------------------ init helpers
    def set_joint(self, name, axis_angle):
        with torch.no_grad():
            self.pose[0, self.names.index(name)] = torch.as_tensor(axis_angle, device=DEV, dtype=torch.float32)

    def find_down_axis(self, joint, child, angle, lod="mid"):
        """Find which local axis rotates `joint` so that `child` moves down (-Y). Returns axis-angle."""
        ji = self.names.index(joint)
        cands = np.concatenate([np.eye(3), -np.eye(3)]) * angle
        poses = (self.pose.detach().clone()).repeat(len(cands), 1, 1)
        poses[:, ji] = torch.from_numpy(cands).float().to(DEV)
        self.cache_identity(lod)
        L = self.layers[lod]
        L._cached_rest_shape = self._base_rest[lod]
        with torch.no_grad():
            out = L.pose(poses * self.pose_mask, transl=self.transl.detach().expand(len(cands), -1),
                         apply_correctives=False, fk_only=True)
        y = out.joints[:, self.names.index(child), 1]
        return cands[int(torch.argmin(y))].tolist()

    def hand_vertex_ids(self, side, lod="mid"):
        return self.lod[lod].ids_for(lambda n: n.startswith(f"{side}Hand"))

    def arm_vertex_ids(self, side, lod="mid"):
        return self.lod[lod].ids_for(lambda n: n.startswith(f"{side}Arm") or n.startswith(f"{side}ForeArm")
                                     or n.startswith(f"{side}Hand"))

    def foot_vertex_ids(self, side, lod="mid"):
        return self.lod[lod].ids_for(lambda n: n.startswith(f"{side}Foot") or n.startswith(f"{side}Toe"))

    def grid_arm(self, side, score_batch, down_aa, lod="low", angles=np.arange(0.7, 1.55, 0.1),
                 swings=np.arange(-0.4, 0.41, 0.2)):
        """Batched grid search arm rotation = down_axis*a + other_axis*b.

        score_batch(arm_verts (B,n,3)) -> (B,) tensor, lower is better.
        """
        ids = self.arm_vertex_ids(side, lod)
        ji = self.names.index(f"{side}Arm")
        down = np.array(down_aa) / np.linalg.norm(down_aa)
        others = [ax for ax in np.eye(3) if abs(ax @ down) < 0.5]
        cands = [down * a + oth * b for a in angles for k, oth in enumerate(others) for b in swings
                 if not (k == 1 and b == 0)]
        cands = np.array(cands)
        poses = self.pose.detach().clone().repeat(len(cands), 1, 1)
        poses[:, ji] = torch.from_numpy(cands).float().to(DEV)
        scores = torch.cat([score_batch(self.pose_batch(poses[i:i + 32], lod)[:, ids])
                            for i in range(0, len(poses), 32)])
        b = int(torch.argmin(scores))
        self.set_joint(f"{side}Arm", cands[b])
        print(f"  {side}Arm grid ({len(cands)} candidates): {np.round(cands[b], 2)} score {scores[b]*1000:.1f}mm")
        return float(scores[b])

    def search_hand_orientation(self, side, score_batch, lod="low"):
        """Batched discrete search over forearm then wrist rotations. Scans are in A-pose, so the index side of the
        hand points forward (+z): a hand turned 180 degrees covers the scan's almost as well and would win at random."""
        index, pinky = (self.names.index(f"{side}Hand{f}1") for f in ("Index", "Pinky"))
        ids = self.hand_vertex_ids(side, lod)
        cands = [np.zeros(3)] + [ax * a for ax in np.eye(3) for a in (np.pi / 2, -np.pi / 2, np.pi)]
        cands = torch.from_numpy(np.array(cands)).float().to(DEV)
        best = None
        for joint in (f"{side}ForeArm", f"{side}Hand"):
            ji = self.names.index(joint)
            poses = self.pose.detach().clone().repeat(len(cands), 1, 1)
            poses[:, ji] = poses[:, ji] + cands
            sc = score_batch(self.pose_batch(poses, lod)[:, ids])
            with torch.no_grad():
                jp = self.layers[lod].pose(poses * self.pose_mask, transl=self.transl.detach().expand(len(poses), -1),
                                           apply_correctives=False, fk_only=True).joints
            across = jp[:, index] - jp[:, pinky]
            forward = across[:, 2] > 0.2 * across.norm(dim=1)
            if forward.any():
                sc = torch.where(forward, sc, torch.full_like(sc, float("inf")))
            b = int(torch.argmin(sc))
            self.set_joint(joint, poses[b, ji])
            best = float(sc[b])
        return best

    # ------------------------------------------------------------------ regularisers
    def reg_terms(self, w_beta=1e-4, w_pose=1e-3, w_scale=1e-1, w_gs=1e-1):
        nonroot = self.pose[0, 1:] * self.pose_mask[1:]
        return (w_beta * (self.betas ** 2).sum() + w_pose * (nonroot ** 2).sum()
                + w_scale * ((self.scales - 1) ** 2).sum() + w_gs * (self.log_gs ** 2).sum())

    def head_mask(self):
        return self.lod["mid"].weight_sum(lambda n: n in ("Head", "HeadEnd", "Jaw", "LeftEye", "RightEye"))

    def lap_term(self, symmetric=False, vertex_w=None):
        d = self.eff_offsets(symmetric)
        e = (torch.sparse.mm(self.lap, d) ** 2).sum(1)
        return (e * vertex_w).mean() if vertex_w is not None else e.mean()


def batched_chamfer(a, b):
    """Symmetric mean NN distance between batched point sets a (B,n,3) and b (m,3) on GPU -> (B,)."""
    d = torch.cdist(a, b[None].expand(a.shape[0], -1, -1))
    return d.min(2).values.mean(1) + d.min(1).values.mean(1)


def vertex_normals(v, f):
    fn = torch.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]], dim=1)
    vn = torch.zeros_like(v).index_add_(0, f[:, 0], fn).index_add_(0, f[:, 1], fn).index_add_(0, f[:, 2], fn)
    return vn / (vn.norm(dim=1, keepdim=True) + 1e-12)


def nn_dist(src, tgt_tree, tgt_pts_t):
    """Distance from src (torch Nx3/2) to nearest target point (static KD-tree). Used by the 2D image fit."""
    _, idx = tgt_tree.query(src.detach().cpu().numpy(), k=1)
    return (src - tgt_pts_t[torch.from_numpy(idx).to(src.device)]).norm(dim=1)


def nn_dist_rev(tgt_pts_t, src):
    """Distance from each target point to nearest src point (dynamic tree on src)."""
    _, idx = cKDTree(src.detach().cpu().numpy()).query(tgt_pts_t.cpu().numpy(), k=1)
    return (tgt_pts_t - src[torch.from_numpy(idx).to(src.device)]).norm(dim=1)


def robust(d, delta=0.02):
    return torch.where(d < delta, d, delta + 0.1 * (d - delta)).mean()


def ensure_scan_world(fit_dir: Path):
    """fit_dir/scan_world.npy (the scan pose's joints, for display_pose.py); computed from params.npz for fits made
    before it was saved. Returns its path, or None without a fit."""
    from display_pose import SCAN_WORLD_FILE
    fit_dir = Path(fit_dir)
    f = fit_dir / SCAN_WORLD_FILE
    if f.exists() or not (fit_dir / "params.npz").exists():
        return f if f.exists() else None
    p = np.load(fit_dir / "params.npz")
    fit = SomaFit(lods=("mid",))
    with torch.no_grad():
        for k in ("betas", "scales", "log_gs", "pose", "transl"):
            getattr(fit, k).copy_(torch.from_numpy(p[k]).to(DEV))
        fit._prepare("mid")
    np.save(f, fit.joint_world("mid"))
    return f


# ---------------------------------------------------------------- export package
_RIG_CACHE = {}


def _lod_rigs_and_maps(layer):
    """Template LOD rigs + barycentric maps mid->low/xlo (cached; independent of the fitted identity)."""
    if "rigs" not in _RIG_CACHE:
        from gpu_query import SurfaceQuery, bary
        rigs = load_lod_rigs_from_usd(layer.data_root / "SOMA_template_rig.usda", ("mid", "low", "xlo"))
        mid_bind = rigs["mid"]["bind_shape"]
        mid_tris = layer.faces.cpu().numpy()
        sq = SurfaceQuery(mid_bind, mid_tris)
        maps = {}
        for lod in ("low", "xlo"):
            _, _, f, uv = sq.closest(torch.from_numpy(rigs[lod]["bind_shape"]).float().to(DEV))
            w = bary(uv).cpu().numpy()
            maps[lod] = (mid_tris[f.cpu().numpy()], w)
        weights = {lod: _dense_skinning_weights(r) for lod, r in rigs.items()}
        _RIG_CACHE.update(rigs=rigs, maps=maps, weights=weights)
    return _RIG_CACHE["rigs"], _RIG_CACHE["maps"], _RIG_CACHE["weights"]


def _similarity_np(a, b):
    """s, R, t minimising |s R a + t - b|^2 (Umeyama)."""
    ma, mb = a.mean(0), b.mean(0)
    A, B = a - ma, b - mb
    U, S, Vt = np.linalg.svd(B.T @ A)
    d = np.array([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ np.diag(d) @ Vt
    s = (S * d).sum() / max((A ** 2).sum(), 1e-12)
    return s, R, mb - s * R @ ma


def build_package(fit: SomaFit, out_path: Path, symmetric=False, extra=None, rest=None):
    """Write an NPZ with skeleton + 3 LOD meshes (rest pose), UVs, skin weights."""
    L = fit.layer
    with torch.no_grad():
        fit._prepare("mid")
        if rest is None:
            rest = fit.rest(use_offsets=True, symmetric=symmetric).cpu().numpy()
    view = L.public_rig_view()
    bind_world = (view.bind_transforms_world[0].cpu().numpy() if view.bind_transforms_world.ndim == 4
                  else view.bind_transforms_world.cpu().numpy()).copy()
    parents = view.joint_parent_ids.cpu().numpy()
    names = list(view.joint_names)
    t2p = view.target_to_public_joint_indices.cpu().numpy()
    # Sync eye/head-end bind pivots with the final rest mesh (graft_head + detail_solve move them
    # independently of SOMA's body-fit betas/scales).
    rd = L._mid_rig_data
    tmpl = rd["bind_shape"].astype(np.float64)
    tmpl_bw = rd["bind_pose_world"].astype(np.float64)
    tmpl_names = list(rd["joint_names"])
    bags = rd["segment_eye_bags"]
    rest64 = rest.astype(np.float64)
    for side, sign in (("Left", 1), ("Right", -1)):
        ids = bags[tmpl[bags, 0] * sign > 0]
        s, R, t = _similarity_np(tmpl[ids], rest64[ids])
        ti, pi = tmpl_names.index(f"{side}Eye"), names.index(f"{side}Eye")
        bind_world[pi, :3, 3] = (s * (R @ tmpl_bw[ti, :3, 3]) + t).astype(np.float32)
        bind_world[pi, :3, :3] = (R @ tmpl_bw[ti, :3, :3]).astype(np.float32)
    hsel = (fit.head_mask().detach().cpu().numpy() > 0.9) & fit.data_mask.cpu().numpy()
    if hsel.sum() > 20:
        s, R, t = _similarity_np(tmpl[hsel], rest64[hsel])
        for jn in ("HeadEnd", "Jaw"):
            if jn in tmpl_names and jn in names:
                ti, pi = tmpl_names.index(jn), names.index(jn)
                bind_world[pi, :3, 3] = (s * (R @ tmpl_bw[ti, :3, 3]) + t).astype(np.float32)
                bind_world[pi, :3, :3] = (R @ tmpl_bw[ti, :3, :3]).astype(np.float32)
    rigs, maps, weights = _lod_rigs_and_maps(L)
    # mid_free: 1 where the surface follows the data, 0 on hands / inner mouth+eyes (bakers fade detail there)
    pkg = dict(joint_names=np.array(names), parents=parents, bind_world=bind_world,
               mid_free=fit.free.detach().cpu().numpy().astype(np.float32))
    for lod, rig in rigs.items():
        if lod == "mid":
            verts = rest
        else:
            fidx, bary = maps[lod]
            verts = (rest[fidx] * bary[..., None]).sum(1)
        w_target = weights[lod]
        w_pub = np.zeros((w_target.shape[0], len(names)), np.float32)
        np.add.at(w_pub.T, t2p, w_target.T)
        uv = rig["uv_data"]
        uvname = "st" if "st" in uv else sorted(uv)[0]
        pkg[f"{lod}_verts"] = verts.astype(np.float32)
        pkg[f"{lod}_fvi"] = np.asarray(rig["face_vert_indices"], np.int32)
        pkg[f"{lod}_fvc"] = np.asarray(rig["face_vert_counts"], np.int32)
        pkg[f"{lod}_uv"] = np.asarray(uv[uvname]["coordinates"], np.float32)
        pkg[f"{lod}_uvidx"] = np.asarray(uv[uvname]["indices"], np.int32)
        pkg[f"{lod}_uvinterp"] = np.array(str(uv[uvname]["interpolation"]))
        pkg[f"{lod}_weights"] = w_pub
    if extra:
        pkg.update(extra)
    # the display A-pose as a rest pose (display_pose.rebind_arrays); the server refreshes it at the slider's amount
    import display_pose as dp
    sw = Path(out_path).parent / dp.SCAN_WORLD_FILE
    scan_world = np.load(sw) if sw.exists() else None
    corr = dp.correction(bind_world.astype(np.float64), parents.astype(int), names, scan_world)
    pkg.update(dp.rebind_arrays(pkg, corr), apose_from_scan=np.bool_(scan_world is not None))
    np.savez(out_path, **pkg)
    return pkg
