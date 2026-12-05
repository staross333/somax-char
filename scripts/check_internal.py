"""Visualise which scan samples are internal (hidden from every outside view)."""
import sys
import numpy as np
import trimesh
from fit_common import outer_surface_mask
from viz import save_views

m = trimesh.load(sys.argv[1], force="mesh")
m.apply_scale(1.70 / m.extents[1])
pts, fid = trimesh.sample.sample_surface(m, 120000, seed=0)
vis = outer_surface_mask(pts)
print(f"internal: {(~vis).sum()} / {len(pts)} ({(~vis).mean()*100:.1f}%)")
hid = pts[~vis]
print("internal bbox", hid.min(0) if len(hid) else None, hid.max(0) if len(hid) else None)
save_views(sys.argv[2], [(pts[vis][::2], m.face_normals[fid][vis][::2], (210, 210, 210)),
                         (hid, None, (230, 40, 40))])
# zoom on head
head = pts[:, 1] > pts[:, 1].max() - 0.28
save_views(sys.argv[2].replace(".png", "_head.png"),
           [(pts[vis & head], m.face_normals[fid][vis & head], (210, 210, 210)), (pts[~vis & head], None, (230, 40, 40))])
