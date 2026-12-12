"""blender -b <file.blend> --python inspect_blend.py : list objects, NLA tracks/strips, frame range."""
import bpy

s = bpy.context.scene
print("FILE", bpy.data.filepath, "frames", s.frame_start, s.frame_end, "fps", s.render.fps)
for ob in bpy.data.objects:
    line = f"  {ob.type:9s} {ob.name} parent={ob.parent.name if ob.parent else None} loc={tuple(round(x, 3) for x in ob.location)}"
    if ob.type == "MESH":
        line += f" verts={len(ob.data.vertices)}"
    print(line)
    ad = ob.animation_data
    if ad:
        print("    action:", ad.action.name if ad.action else None)
        for tr in ad.nla_tracks:
            print("    track", tr.name, [(st.name, st.frame_start, st.frame_end) for st in tr.strips])
