"""GPU closest-point queries on triangle meshes (NVIDIA Warp BVH).

`SurfaceQuery` wraps a (static or refittable) mesh. `closest(points)` returns, per query point,
the closest surface point, the face normal there, the face index and barycentrics.
Gradients are not traced through Warp: callers use the closest point as a fixed target
(ICP-style), which gives the exact gradient of the point-to-surface distance.
"""
import numpy as np
import torch
import warp as wp

from soma.geometry._warp_init import ensure_warp_initialized

ensure_warp_initialized()


@wp.kernel
def _closest_kernel(mesh: wp.uint64, pts: wp.array(dtype=wp.vec3), max_dist: float,
                    out_p: wp.array(dtype=wp.vec3), out_n: wp.array(dtype=wp.vec3),
                    out_f: wp.array(dtype=wp.int32), out_uv: wp.array(dtype=wp.vec2)):
    tid = wp.tid()
    q = wp.mesh_query_point_no_sign(mesh, pts[tid], max_dist)
    if q.result:
        out_p[tid] = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
        out_n[tid] = wp.mesh_eval_face_normal(mesh, q.face)
        out_f[tid] = q.face
        out_uv[tid] = wp.vec2(q.u, q.v)
    else:
        out_p[tid] = pts[tid]
        out_n[tid] = wp.vec3(0.0, 0.0, 0.0)
        out_f[tid] = -1
        out_uv[tid] = wp.vec2(0.0, 0.0)


def bary(uv):
    """Warp's (u, v) -> weights of the face's 3 corners. Warp evaluates p0*u + p1*v + p2*(1-u-v)."""
    return torch.stack([uv[:, 0], uv[:, 1], 1 - uv[:, 0] - uv[:, 1]], 1)


@wp.kernel
def _ray_kernel(mesh: wp.uint64, org: wp.array(dtype=wp.vec3), dirs: wp.array(dtype=wp.vec3), max_t: float,
                out_t: wp.array(dtype=float), out_f: wp.array(dtype=wp.int32), out_uv: wp.array(dtype=wp.vec2)):
    tid = wp.tid()
    q = wp.mesh_query_ray(mesh, org[tid], dirs[tid], max_t)
    if q.result:
        out_t[tid] = q.t
        out_f[tid] = q.face
        out_uv[tid] = wp.vec2(q.u, q.v)
    else:
        out_t[tid] = -1.0
        out_f[tid] = -1
        out_uv[tid] = wp.vec2(0.0, 0.0)


class SurfaceQuery:
    def __init__(self, verts, faces, device="cuda"):
        self.device = device
        self.faces_t = torch.as_tensor(np.asarray(faces) if not torch.is_tensor(faces) else faces,
                                       dtype=torch.int32, device=device).contiguous()
        # own copy: refit() writes into this buffer, it must never alias the caller's tensor
        self._verts = torch.as_tensor(verts, dtype=torch.float32, device=device).detach().clone().contiguous()
        self._wp_points = wp.from_torch(self._verts, dtype=wp.vec3)
        self.mesh = wp.Mesh(points=self._wp_points, indices=wp.from_torch(self.faces_t.reshape(-1)))

    def refit(self, verts):
        """Update vertex positions (same topology) and refit the BVH."""
        self._verts.copy_(verts.detach().to(torch.float32))
        self.mesh.refit()

    def closest(self, pts, max_dist=10.0):
        pts = pts.detach().to(torch.float32).contiguous()
        n = pts.shape[0]
        out_p = torch.empty(n, 3, device=self.device)
        out_n = torch.empty(n, 3, device=self.device)
        out_f = torch.empty(n, dtype=torch.int32, device=self.device)
        out_uv = torch.empty(n, 2, device=self.device)
        wp.launch(_closest_kernel, dim=n, inputs=[self.mesh.id, wp.from_torch(pts, dtype=wp.vec3), float(max_dist)],
                  outputs=[wp.from_torch(out_p, dtype=wp.vec3), wp.from_torch(out_n, dtype=wp.vec3),
                           wp.from_torch(out_f, dtype=wp.int32), wp.from_torch(out_uv, dtype=wp.vec2)],
                  device=self.device)
        return out_p, out_n, out_f.long(), out_uv

    def closest_on_verts(self, pts, verts_with_grad):
        """Closest point on this (model) mesh expressed via barycentrics of `verts_with_grad` (differentiable)."""
        _, _, f, uv = self.closest(pts)
        ok = f >= 0
        f = f.clamp(min=0)
        tri = self.faces_t.long()[f]
        w = bary(uv)
        p = (verts_with_grad[tri] * w[..., None]).sum(1)
        return p, ok, tri, w

    def ray(self, org, dirs, max_t):
        """First hit along each ray (both-sided triangles). Returns t (-1 = miss), face, uv."""
        org = org.detach().to(torch.float32).contiguous()
        dirs = dirs.detach().to(torch.float32).contiguous()
        n = org.shape[0]
        out_t = torch.empty(n, device=self.device)
        out_f = torch.empty(n, dtype=torch.int32, device=self.device)
        out_uv = torch.empty(n, 2, device=self.device)
        wp.launch(_ray_kernel, dim=n, inputs=[self.mesh.id, wp.from_torch(org, dtype=wp.vec3),
                                              wp.from_torch(dirs, dtype=wp.vec3), float(max_t)],
                  outputs=[wp.from_torch(out_t), wp.from_torch(out_f, dtype=wp.int32),
                           wp.from_torch(out_uv, dtype=wp.vec2)], device=self.device)
        return out_t, out_f.long(), out_uv


def outer_faces_mask(verts, faces, n_dirs=48, pix=0.004, tol=0.004, device="cuda"):
    """Per-face visibility from outside (orthographic depth test from n_dirs directions, on GPU).

    Uses face centroids plus the 3 edge midpoints-to-centroid points for robustness; a face is
    kept if any of its probe points is visible in any direction.
    """
    v = torch.as_tensor(verts, dtype=torch.float32, device=device)
    f = torch.as_tensor(faces, dtype=torch.long, device=device)
    tri = v[f]
    c = tri.mean(1)
    probes = torch.cat([c, (tri + 2 * c[:, None]).reshape(-1, 3) / 3.0])  # centroid + 3 inner points
    owner = torch.cat([torch.arange(len(f), device=device), torch.arange(len(f), device=device).repeat_interleave(3)])
    p = probes - probes.mean(0)
    i = torch.arange(n_dirs, device=device, dtype=torch.float32) + 0.5
    phi = torch.arccos(1 - 2 * i / n_dirs)
    th = np.pi * (1 + 5 ** 0.5) * i
    dirs = torch.stack([torch.cos(th) * torch.sin(phi), torch.cos(phi), torch.sin(th) * torch.sin(phi)], 1)
    vis = torch.zeros(len(p), dtype=torch.bool, device=device)
    for d in dirs:
        a = torch.tensor([1.0, 0, 0], device=device) if abs(d[0]) < 0.9 else torch.tensor([0, 1.0, 0], device=device)
        u = torch.linalg.cross(d, a); u = u / u.norm()
        w = torch.linalg.cross(d, u)
        iu = torch.floor(p @ u / pix).long(); iv = torch.floor(p @ w / pix).long()
        iu -= iu.min(); iv -= iv.min()
        key = iu * (iv.max() + 1) + iv
        depth = p @ d
        zmax = torch.full((int(key.max()) + 1,), -1e9, device=device)
        zmax.scatter_reduce_(0, key, depth, reduce="amax")
        vis |= depth >= zmax[key] - tol
    keep = torch.zeros(len(f), dtype=torch.bool, device=device)
    keep[owner[vis]] = True
    return keep.cpu().numpy()
