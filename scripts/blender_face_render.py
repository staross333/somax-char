"""blender -b -P blender_face_render.py -- mesh.obj out.png   (front + 3/4 + side of the head, workbench)"""
import math
import sys

import bpy
import numpy as np

src, dst = sys.argv[sys.argv.index("--") + 1:][:2]
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
bpy.ops.wm.obj_import(filepath=src, forward_axis="NEGATIVE_Z", up_axis="Y")
ob = next(o for o in scene.objects if o.type == "MESH")
for p in ob.data.polygons:
    p.use_smooth = True
pts = np.array([ob.matrix_world @ v.co for v in ob.data.vertices])
top = pts[:, 2].max()
head = pts[pts[:, 2] > top - 0.27]
ctr = (head.min(0) + head.max(0)) / 2
eng = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
scene.render.engine = "BLENDER_WORKBENCH" if "BLENDER_WORKBENCH" in eng else eng[0]
scene.display.shading.light = "STUDIO"
scene.display.shading.color_type = "SINGLE"
scene.display.shading.single_color = (0.85, 0.68, 0.58)
scene.display.shading.show_cavity = True
print("ENGINE", scene.render.engine, eng)
mat = bpy.data.materials.new("skin")
mat.diffuse_color = (0.85, 0.68, 0.58, 1)
if hasattr(mat, "use_nodes"):
    mat.use_nodes = True
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf:
        bsdf.inputs[0].default_value = (0.85, 0.68, 0.58, 1)
ob.data.materials.clear()
ob.data.materials.append(mat)
for rot, en in (((50, 0, 20), 3.0), ((60, 0, -120), 1.2)):
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = en
    sun.rotation_euler = tuple(math.radians(r) for r in rot)
    scene.collection.objects.link(sun)
world = bpy.data.worlds.new("w")
scene.world = world
world.color = (0.15, 0.15, 0.17)
scene.render.resolution_x, scene.render.resolution_y = 500, 560
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
cam.data.type = "ORTHO"
cam.data.ortho_scale = 0.32
scene.collection.objects.link(cam)
scene.camera = cam
imgs = []
for k, ang in enumerate((0, 35, 90)):
    a = math.radians(ang)
    cam.location = (ctr[0] + 2 * math.sin(a), ctr[1] - 2 * math.cos(a), ctr[2])
    cam.rotation_euler = (math.radians(90), 0, a)
    scene.render.filepath = dst.replace(".png", f"_{k}.png")
    bpy.ops.render.render(write_still=True)
