"""Compare scan vs fit (with / without normal map) under the same light.

blender -b --factory-startup -P blender_detail_render.py -- <export.blend> <package.npz> <scan.glb> <params.npz|scale> <out_dir>
Renders the posed fit (package posed_mid, exported material) and the scan, front + 3/4 torso views.
"""
import math
import sys
from pathlib import Path

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
blend, pkg_path, scan_path, out_dir = argv[0], argv[1], argv[2], Path(argv[4])
scan_scale = float(np.load(argv[3])["scan_scale"]) if argv[3].endswith(".npz") else float(argv[3])
out_dir.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.open_mainfile(filepath=blend)
scene = bpy.context.scene
pkg = np.load(pkg_path)
C = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], np.float64)

lod0 = next(o for o in scene.objects if o.type == "MESH" and o.name.endswith("LOD0"))
mat = lod0.data.materials[0]
for o in list(scene.objects):
    if o.type in {"MESH", "ARMATURE"}:
        o.hide_render = True

# posed fit mesh = LOD0 topology/UVs with posed_mid positions
me = lod0.data.copy()
me.vertices.foreach_set("co", (pkg["posed_mid"].astype(np.float64) @ C.T).astype(np.float32).ravel())
me.update()
fit = bpy.data.objects.new("fit_posed", me)
fit.modifiers.clear()
scene.collection.objects.link(fit)

bpy.ops.import_scene.gltf(filepath=scan_path)
scan = [o for o in bpy.context.selected_objects if o.type == "MESH"][0]
# bake the GLB node transforms (as trimesh does), then apply the fit's scan scale about the origin
mw = scan.matrix_world.copy()
scan.parent = None
scan.data.transform(mw)
scan.matrix_world.identity()
scan.scale = (scan_scale,) * 3
bpy.context.view_layer.update()

eng = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
scene.render.engine = "BLENDER_EEVEE" if "BLENDER_EEVEE" in eng else eng[0]
scene.render.resolution_x, scene.render.resolution_y = 700, 700
scene.render.film_transparent = False
if scene.world is None:
    scene.world = bpy.data.worlds.new("w")
scene.world.use_nodes = True
bg = next(n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND")
bg.inputs[0].default_value = (0.25, 0.25, 0.27, 1)
bg.inputs[1].default_value = 0.6
for i, (rx, rz, e) in enumerate(((55, -35, 3.0), (70, 60, 1.2))):
    s = bpy.data.objects.new(f"sun{i}", bpy.data.lights.new(f"sun{i}", "SUN"))
    s.data.energy = e
    s.rotation_euler = (math.radians(rx), 0, math.radians(rz))
    scene.collection.objects.link(s)

v = np.array([fit.matrix_world @ vv.co for vv in me.vertices])
top = v[:, 2].max()
ctr = np.array([v[:, 0].mean(), 0, top - 0.42])  # chest / torso
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
cam.data.type = "ORTHO"
cam.data.ortho_scale = 0.62
scene.collection.objects.link(cam)
scene.camera = cam
nmap = next((n for n in mat.node_tree.nodes if n.type == "NORMAL_MAP"), None)

for view, ang in (("front", 0), ("side", 40)):
    a = math.radians(ang)
    cam.location = (ctr[0] + 3 * math.sin(a), ctr[1] - 3 * math.cos(a), ctr[2])
    cam.rotation_euler = (math.radians(90), 0, a)
    for tag, show, strength in (("scan", scan, None), ("fit_flat", fit, 0.0), ("fit_normal", fit, 1.0)):
        scan.hide_render = show is not scan
        fit.hide_render = show is not fit
        if nmap is not None and strength is not None:
            nmap.inputs[0].default_value = strength
        scene.render.filepath = str(out_dir / f"{view}_{tag}.png")
        bpy.ops.render.render(write_still=True)
print("renders done", out_dir)
