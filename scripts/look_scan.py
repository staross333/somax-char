import sys
import numpy as np
import trimesh
from viz import save_views

m = trimesh.load(sys.argv[1], force="mesh")
pts, fid = trimesh.sample.sample_surface(m, 300000, seed=0)
save_views(sys.argv[2], [(pts, m.face_normals[fid], (200, 200, 200))])
