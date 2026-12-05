"""Run inside Blender: blender -b <Character.blend> -P blender_anim_check.py -- <out_dir> [frame ...]
Renders LOD0 at a few timeline frames (workbench, textured) to eyeball the baked demo clips."""
import math
import sys
from pathlib import Path

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
out = Path(argv[0]).resolve()
frames = [int(f) for f in argv[1:]] or [60, 200, 450, 600, 800, 950]
scene = bpy.context.scene
for o in scene.objects:
    if o.type == "MESH":
        o.hide_render = "_LOD1" in o.name or "_LOD2" in o.name
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
cam.data.type = "ORTHO"
cam.data.ortho_scale = 2.3
cam.location = (2.2 * math.sin(math.radians(30)), -6, 0.95)
cam.rotation_euler = (math.radians(90), 0, math.radians(30) * 0.35)
scene.collection.objects.link(cam)
scene.camera = cam
scene.render.engine = "BLENDER_WORKBENCH"
scene.display.shading.color_type = "TEXTURE"
scene.render.resolution_x, scene.render.resolution_y = 360, 520
for f in frames:
    scene.frame_set(f)
    scene.render.filepath = str(out / f"anim_{f:04d}.png")
    bpy.ops.render.render(write_still=True)
print("rendered", frames)
