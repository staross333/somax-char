"""Render several OBJs (same frame, Y-up, +Z front) side by side from behind, hips/legs, smooth workbench shading.

blender -b --factory-startup -P blender_compare_objs.py -- <out.png> <a.obj> [<b.obj> ...] [--view back|front]
       [--band 0.25,0.62]   (height band shown, as fractions of the first mesh's height)
"""
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
view = argv[argv.index("--view") + 1] if "--view" in argv else "back"
band = [float(x) for x in argv[argv.index("--band") + 1].split(",")] if "--band" in argv else [0.25, 0.62]
skip = {i + 1 for i, a in enumerate(argv) if a in ("--view", "--band")}
args = [a for i, a in enumerate(argv) if not a.startswith("--") and i not in skip]
out, objs = args[0], args[1:]

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
meshes = []
for k, path in enumerate(objs):
    bpy.ops.wm.obj_import(filepath=path)  # Y-up -> Blender Z-up; body front (+Z) -> -Y
    ob = bpy.context.selected_objects[0]
    for p in ob.data.polygons:
        p.use_smooth = True
    meshes.append(ob)
bb = [ob.matrix_world @ Vector(c) for c in meshes[0].bound_box]
zmin, zmax = min(v.z for v in bb), max(v.z for v in bb)
xw = max(v.x for v in bb) - min(v.x for v in bb)
gap = xw * 0.75
for k, ob in enumerate(meshes):
    ob.location.x += (k - (len(meshes) - 1) / 2) * gap
z0, z1 = zmin + band[0] * (zmax - zmin), zmin + band[1] * (zmax - zmin)

cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
scene.collection.objects.link(cam)
cam.data.type = "ORTHO"
cam.data.ortho_scale = max(z1 - z0, gap * len(meshes)) * 1.02
y = 5.0 if view == "back" else -5.0
cam.location = (0, y, (z0 + z1) / 2)
cam.rotation_euler = (1.5708, 0, 3.14159 if view == "back" else 0)
scene.camera = cam
scene.render.engine = "BLENDER_WORKBENCH"
sh = scene.display.shading
sh.light = "STUDIO"
sh.color_type = "SINGLE"
sh.single_color = (0.85, 0.75, 0.68)
sh.show_cavity = False
sh.show_specular_highlight = True
w = gap * len(meshes)
cam.data.ortho_scale = max(z1 - z0, w)
scene.render.resolution_x = 700 * len(meshes)
scene.render.resolution_y = max(1, int(scene.render.resolution_x * (z1 - z0) / w))
scene.render.filepath = out
bpy.ops.render.render(write_still=True)
print("wrote", out)
