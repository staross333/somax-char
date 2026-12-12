"""Demo scene: every jobs/*/export/*.blend character (skeleton + LOD0 + eyes + hair) side by side, same clips in sync.

blender -b --factory-startup --python scripts/build_demo_blend.py -- [out.blend] [spacing_m]
Characters are appended (not linked) so their NLA strips can be retimed onto one shared timeline: each clip starts
on the same frame for everyone (the exports differ, e.g. idle is trimmed per character).
"""
import math
import sys
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[1]
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
out = Path(argv[0]) if argv else ROOT / "data" / "demo_characters.blend"
spacing = float(argv[1]) if len(argv) > 1 else 1.4
GAP = 10  # frames between clips, as in blender_export.py

# empty scene
for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob)
scene = bpy.context.scene

blends = sorted(ROOT.glob("jobs/*/export/*.blend"))
chars = []  # (name, armature)
for path in blends:
    with bpy.data.libraries.load(str(path), link=False) as (src, dst):
        dst.objects = [n for n in src.objects
                       if n.endswith(("_Skeleton", "_LOD0", "_LeftEye", "_RightEye", "_Hair"))]
    arm = next(o for o in dst.objects if o.type == "ARMATURE")
    name = arm.name[:-len("_Skeleton")]
    col = bpy.data.collections.new(name)
    scene.collection.children.link(col)
    for o in dst.objects:
        col.objects.link(o)
    chars.append((name, arm))
    print("appended", path.relative_to(ROOT), [o.name for o in dst.objects])

# shared timeline: clip order from the first character, each clip slot as long as its longest version
clips = [tr.name for tr in chars[0][1].animation_data.nla_tracks if tr.name != "APose"]
length = {c: max(next(t for t in a.animation_data.nla_tracks if t.name == c).strips[0].action_frame_end
                 - next(t for t in a.animation_data.nla_tracks if t.name == c).strips[0].action_frame_start + 1
                 for _, a in chars) for c in clips}
start, t = {}, 1
for c in clips:
    start[c] = t
    t += int(length[c]) + GAP
frame_end = t - GAP - 1

for i, (name, arm) in enumerate(chars):
    arm.location.x = (i - (len(chars) - 1) / 2) * spacing
    ad = arm.animation_data
    ad.action = None  # the export opens on the A-pose action; clear it so the NLA tracks play
    for tr in list(ad.nla_tracks):
        if tr.name not in start:
            ad.nla_tracks.remove(tr)
            continue
        old = tr.strips[0]
        act, slot = old.action, getattr(old, "action_slot", None)
        tr.strips.remove(old)
        st = tr.strips.new(tr.name, start[tr.name], act)
        st.extrapolation = "NOTHING"
        if slot is not None and hasattr(st, "action_slot"):
            st.action_slot = slot
    # name label on the floor in front of the character
    cu = bpy.data.curves.new(f"{name}_Label", "FONT")
    cu.body, cu.size, cu.align_x = name, 0.09, "CENTER"
    lab = bpy.data.objects.new(f"{name}_Label", cu)
    lab.location = (arm.location.x, -0.55, 0.002)
    bpy.data.collections[name].objects.link(lab)

# timeline markers at each clip start
for c in clips:
    scene.timeline_markers.new(c, frame=start[c])
scene.frame_start, scene.frame_end = 1, frame_end
scene.render.fps = 30

# floor, light, camera framing the line
width = (len(chars) - 1) * spacing + 2.0
bpy.ops.mesh.primitive_plane_add(size=1)
floor = bpy.context.object
floor.name = "Floor"
floor.scale = (width * 3, 60, 1)  # reaches the horizon behind the line
fmat = bpy.data.materials.new("Floor")
fmat.use_nodes = True
fb = next(n for n in fmat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
fb.inputs[0].default_value = (0.35, 0.35, 0.37, 1)
floor.data.materials.append(fmat)

sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
sun.data.energy = 3.0
sun.rotation_euler = (math.radians(50), 0, math.radians(25))
scene.collection.objects.link(sun)

cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
cam.data.lens = 50
cam.data.sensor_fit = "HORIZONTAL"
half_fov = math.atan(cam.data.sensor_width / 2 / cam.data.lens)
dist = max(4.0, (width / 2 + 0.3) / math.tan(half_fov))  # whole line in frame
cam.location = (0, -dist, 1.0)
cam.rotation_euler = (math.radians(90), 0, 0)
scene.collection.objects.link(cam)
scene.camera = cam
scene.render.resolution_x, scene.render.resolution_y = 1920, 1080
eng = [i.identifier for i in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
scene.render.engine = next((e for e in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE") if e in eng), scene.render.engine)
scene.frame_set(start.get("idle", 1) + 20)

out.parent.mkdir(parents=True, exist_ok=True)
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=str(out), relative_remap=True)
missing = [im.name for im in bpy.data.images if im.source == "FILE" and not Path(bpy.path.abspath(im.filepath)).exists()]
print("clips:", {c: (start[c], start[c] + int(length[c]) - 1) for c in clips})
print("saved", out, f"{len(chars)} characters, frames 1-{frame_end}, missing images: {missing}")
