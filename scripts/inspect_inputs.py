"""Inspect the input GLB and SOMA template so we know scale/orientation."""
import sys
import numpy as np
import trimesh
import torch

glb = sys.argv[1]
scene = trimesh.load(glb, force="scene")
print("geoms:", {k: (type(g).__name__, getattr(g, "vertices", np.zeros((0, 3))).shape) for k, g in scene.geometry.items()})
mesh = scene.to_geometry() if hasattr(scene, "to_geometry") else scene.dump(concatenate=True)
print("verts", mesh.vertices.shape, "faces", mesh.faces.shape)
print("bounds", mesh.bounds, "extent", mesh.extents)
print("visual", type(mesh.visual).__name__)

from soma import SOMALayer
layer = SOMALayer(identity_model_type="soma", device="cuda", lod="mid")
print("K", layer.num_shape_components, "scale params", layer.num_scale_params)
print("scale names", layer.scale_param_names)
ident = torch.zeros(1, layer.num_shape_components, device="cuda")
out = layer(torch.zeros(1, 77, 3, device="cuda"), ident)
v = out.vertices[0].detach().cpu().numpy()
print("soma verts", v.shape, "bounds", v.min(0), v.max(0))
j = out.joints[0].detach().cpu().numpy()
names = list(layer.public_joint_names)[1:]
for n in ["Hips", "Head", "LeftArm", "LeftForeArm", "LeftHand", "LeftLeg", "LeftFoot"]:
    if n in names:
        print(n, j[names.index(n)])
print("joint names", names)
print("rig keys", sorted(layer._public_mid_rig_data.keys()))
