"""Run inside Blender:
  blender -b -P blender_export.py -- <package.npz> <albedo.png> <out.fbx> <name> [--verify]
      [--detail detail_bake.npz] [--hair hair_export.npz] [--formats fbx,glb,blend] [--pose_amount 0..1]

Builds one armature (78 public SOMA joints) + 3 skinned LOD meshes from a fit package,
assigns a single material with the baked albedo, exports FBX + GLB + .blend (or the --formats subset), and with
--verify re-imports the FBX, poses a few bones and renders a check image.
--hair (hair.export_npz): the hair cards as one more mesh, skinned to the head and to one bone per
spring-chain segment (Hair<chain>_<segment>, parented to Head), the way the web viewer drives them.
The display A-pose (display_pose.py, --pose_amount strength) is the rest / bind pose: the armature is built in it
and the meshes are its rest meshes (display_pose.rebind_arrays), so clothing and retargeting start from it.
It is also an "APose" clip (identity) in the FBX / GLB and the .blend's opening action; the clips stay on the NLA
tracks, sampled on SOMA's bind (their joint world transforms) and keyed relative to the A-pose rest.
"""
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1:]
pkg_path, tex_path, fbx_path, name = argv[:4]
fbx_path = str(Path(fbx_path).resolve())
formats = set(argv[argv.index("--formats") + 1].split(",")) if "--formats" in argv else {"fbx", "glb", "blend"}
verify = "--verify" in argv and "fbx" in formats
pose_amount = float(argv[argv.index("--pose_amount") + 1]) if "--pose_amount" in argv else 1.0
pkg = np.load(pkg_path)
out_dir = Path(fbx_path).parent
out_dir.mkdir(parents=True, exist_ok=True)

# SOMA: Y-up, +Z forward, metres  ->  Blender: Z-up, -Y forward
C = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], np.float64)
C4 = np.eye(4)
C4[:3, :3] = C


def atlas_uv(uv):
    tile = np.clip(np.floor(uv[:, 0]), 0, 2)
    local = np.stack([uv[:, 0] - tile, uv[:, 1]], 1)
    off = np.stack([(tile % 2) * 0.5, 0.5 - (tile // 2) * 0.5], 1)
    return local * 0.5 + off


bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

# ---------------------------------------------------------------- armature
names = [str(n) for n in pkg["joint_names"]]
parents = pkg["parents"].astype(int)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import display_pose  # noqa: E402

soma_bind = pkg["bind_world"].astype(np.float64)  # (J,4,4) column-vector convention; the clips are defined on it
_, _, _, _corr = display_pose.load_for_package(pkg_path)
rebind = display_pose.rebind_arrays(pkg, _corr, pose_amount)
bind = rebind["apose_bind_world"].astype(np.float64)  # the display A-pose: the exported rest / bind pose
to_apose = bind @ np.linalg.inv(soma_bind)  # per joint: SOMA rest space -> A-pose rest space (rigid parts)
print(f"rest pose: display A-pose at amount {pose_amount:.2f}")
bind_b = np.einsum("ij,njk->nik", C4, bind)
heads = bind_b[:, :3, 3]
children = {i: [c for c in range(len(names)) if parents[c] == i and c != i] for i in range(len(names))}

arm_data = bpy.data.armatures.new(f"{name}_Skeleton")
arm_obj = bpy.data.objects.new(f"{name}_Skeleton", arm_data)
scene.collection.objects.link(arm_obj)
bpy.context.view_layer.objects.active = arm_obj
bpy.ops.object.mode_set(mode="EDIT")
ebones = []
for i, n in enumerate(names):
    eb = arm_data.edit_bones.new(n)
    h = Vector(heads[i])
    kids = [c for c in children[i] if not names[c].endswith("Eye") and names[c] != "Jaw"] or children[i]
    if kids:
        tail = Vector(heads[kids[0]])
    elif parents[i] != i and i > 0:
        d = h - Vector(heads[parents[i]])
        tail = h + d.normalized() * max(0.3 * d.length, 0.02)
    else:
        tail = h + Vector((0, 0, 0.1))
    if (tail - h).length < 1e-3:
        tail = h + Vector((0, 0, 0.05))
    eb.head, eb.tail = h, tail
    eb.align_roll(Vector(bind_b[i, :3, 2]))
    ebones.append(eb)
for i, eb in enumerate(ebones):
    if parents[i] != i and parents[i] >= 0 and i > 0:
        eb.parent = ebones[parents[i]]
        eb.use_connect = False
bpy.ops.object.mode_set(mode="OBJECT")

# ---------------------------------------------------------------- material
mat = bpy.data.materials.new(f"{name}_Skin")
mat.use_nodes = True
nt = mat.node_tree
bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
img_node = nt.nodes.new("ShaderNodeTexImage")
# every texture the .blend uses sits next to it (paths made relative on save): the folder can be moved
albedo_out = out_dir / f"{name}_albedo.png"
albedo_out.write_bytes(Path(tex_path).read_bytes())
img_node.image = bpy.data.images.load(str(albedo_out.resolve()))
nt.links.new(img_node.outputs[0], bsdf.inputs[0])
rough = next((i for i in bsdf.inputs if i.identifier == "Roughness"), None)
if rough is not None:
    rough.default_value = 0.6


def polys_of(lod):
    fvi, fvc = pkg[f"{lod}_fvi"], pkg[f"{lod}_fvc"]
    starts = np.concatenate([[0], np.cumsum(fvc)[:-1]])
    return [fvi[s:s + c].tolist() for s, c in zip(starts, fvc)]


def bake_normal_map(detail_path, out_png):
    """Object-space hi-res normals (from bake_texture.py) -> tangent-space map, using Blender's
    MikkTSpace tangents of the posed LOD0 (same UVs/topology as the exported mesh)."""
    d = np.load(detail_path)
    me = bpy.data.meshes.new("_bake_tmp")
    me.from_pydata((pkg["posed_mid"].astype(np.float64) @ C.T).tolist(), [], polys_of("mid"))
    me.update()
    uvl = me.uv_layers.new(name="UVMap")
    uvl.data.foreach_set("uv", atlas_uv(pkg["mid_uv"])[pkg["mid_uvidx"]].astype(np.float32).ravel())
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    me.calc_tangents(uvmap="UVMap")
    nl = len(me.loops)
    tan = np.empty(nl * 3, np.float32); me.loops.foreach_get("tangent", tan); tan = tan.reshape(-1, 3)
    sgn = np.empty(nl, np.float32); me.loops.foreach_get("bitangent_sign", sgn)
    nor = np.empty(nl * 3, np.float32); me.loops.foreach_get("normal", nor); nor = nor.reshape(-1, 3)
    bit = sgn[:, None] * np.cross(nor, tan)
    bpy.data.meshes.remove(me)
    tri_loop, tid, bw, hn = d["tri_loop"], d["tid"], d["bary"], d["normal"]
    R = tid.shape[0]
    rgb = np.zeros((R, R, 3), np.float32)
    unit = lambda x: x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)  # noqa: E731
    for r0 in range(0, R, 256):  # row chunks keep memory low
        L = tri_loop[tid[r0:r0 + 256]]           # (rows, R, 3) loop ids
        w = bw[r0:r0 + 256][..., None]
        T = unit((tan[L] * w).sum(-2)); B = unit((bit[L] * w).sum(-2)); N = unit((nor[L] * w).sum(-2))
        h = hn[r0:r0 + 256] @ C.T.astype(np.float32)
        ts = unit(np.stack([(h * T).sum(-1), (h * B).sum(-1), (h * N).sum(-1)], -1))
        rgb[r0:r0 + 256] = ts * 0.5 + 0.5
    img = bpy.data.images.new(Path(out_png).stem, R, R, alpha=False)
    img.colorspace_settings.name = "Non-Color"
    rgba = np.concatenate([rgb[::-1], np.ones((R, R, 1), np.float32)], -1)  # Blender rows: bottom first
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = str(out_png)
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)  # a generated image would not point to the file in the .blend
    img = bpy.data.images.load(str(Path(out_png).resolve()))
    print("normal map written", out_png)
    return img


if "--detail" in argv:
    nimg = bake_normal_map(argv[argv.index("--detail") + 1], out_dir / f"{name}_normal.png")
    nimg.colorspace_settings.name = "Non-Color"
    ntex = nt.nodes.new("ShaderNodeTexImage")
    ntex.image = nimg
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.space = "TANGENT"
    nmap.uv_map = "UVMap"
    nt.links.new(ntex.outputs[0], next(i for i in nmap.inputs if i.identifier == "Color"))
    nt.links.new(nmap.outputs[0], next(i for i in bsdf.inputs if i.identifier == "Normal"))
    hp = Path(argv[argv.index("--detail") + 1]).with_name("height.png")
    if hp.exists():
        (out_dir / f"{name}_height.png").write_bytes(hp.read_bytes())

# ---------------------------------------------------------------- LOD meshes
for li, lod in enumerate(("mid", "low", "xlo")):
    v = rebind[f"apose_{lod}_verts"].astype(np.float64) @ C.T
    polys = polys_of(lod)
    me = bpy.data.meshes.new(f"{name}_LOD{li}")
    me.from_pydata(v.tolist(), [], polys)
    me.update()
    uv = atlas_uv(pkg[f"{lod}_uv"])[pkg[f"{lod}_uvidx"]]
    uvl = me.uv_layers.new(name="UVMap")
    uvl.data.foreach_set("uv", uv.astype(np.float32).ravel())
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    me.materials.append(mat)
    ob = bpy.data.objects.new(f"{name}_LOD{li}", me)
    scene.collection.objects.link(ob)
    ob.parent = arm_obj
    mod = ob.modifiers.new("Armature", "ARMATURE")
    mod.object = arm_obj
    W = pkg[f"{lod}_weights"]
    # keep top-8 influences, renormalise (engine friendly)
    order = np.argsort(-W, axis=1)[:, :8]
    topw = np.take_along_axis(W, order, 1)
    topw[topw < 1e-4] = 0
    topw /= topw.sum(1, keepdims=True) + 1e-12
    groups = [ob.vertex_groups.new(name=n) for n in names]
    for vi in range(len(v)):
        for j, w in zip(order[vi], topw[vi]):
            if w > 0:
                groups[j].add([vi], float(w), "REPLACE")
    # drop empty groups
    used = set(np.unique(order[topw > 0]).tolist())
    for j in sorted(set(range(len(names))) - used, reverse=True):
        ob.vertex_groups.remove(groups[j])
    if li > 0:
        ob.hide_render = True
    print(f"{lod}: {len(v)} verts, {len(polys)} polys")

# ---------------------------------------------------------------- eyeballs (eyes.py), rigid on the eye bones
eyes_path = Path(pkg_path).with_name("eyes.npz")
if eyes_path.exists():
    ed = np.load(eyes_path)
    emat = bpy.data.materials.new(f"{name}_Eye")
    emat.use_nodes = True
    ent = emat.node_tree
    ebsdf = next(n for n in ent.nodes if n.type == "BSDF_PRINCIPLED")
    attr = ent.nodes.new("ShaderNodeVertexColor")
    attr.layer_name = "Col"
    ent.links.new(attr.outputs[0], ebsdf.inputs[0])
    er = next((i for i in ebsdf.inputs if i.identifier == "Roughness"), None)
    if er is not None:
        er.default_value = 0.15
    for side in ("Left", "Right"):
        T = to_apose[names.index(f"{side}Eye")]  # rigid on the eye bone: follows it into the A-pose
        v = (ed[f"{side}_verts"].astype(np.float64) @ T[:3, :3].T + T[:3, 3]) @ C.T
        fvi, fvc = ed[f"{side}_fvi"], ed[f"{side}_fvc"]
        starts = np.concatenate([[0], np.cumsum(fvc)[:-1]])
        me = bpy.data.meshes.new(f"{name}_{side}Eye")
        me.from_pydata(v.tolist(), [], [fvi[s:s + c].tolist() for s, c in zip(starts, fvc)])
        me.update()
        ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
        col = np.concatenate([ed[f"{side}_col"], np.ones((len(v), 1), np.float32)], 1)
        ca.data.foreach_set("color", col.ravel())
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
        me.materials.append(emat)
        ob = bpy.data.objects.new(f"{name}_{side}Eye", me)
        scene.collection.objects.link(ob)
        ob.parent = arm_obj
        mod = ob.modifiers.new("Armature", "ARMATURE")
        mod.object = arm_obj
        ob.vertex_groups.new(name=f"{side}Eye").add(list(range(len(v))), 1.0, "REPLACE")
        print(f"{side} eye: {len(v)} verts")

# ---------------------------------------------------------------- hair (hair.py), cards on spring-chain bones
if "--hair" in argv:
    hd = np.load(argv[argv.index("--hair") + 1])
    head_name = names[int(hd["head_joint"])]
    Th = to_apose[int(hd["head_joint"])]  # the hair is placed on SOMA's rest head: carry it with the head
    to_rest = lambda p: (p.astype(np.float64) @ Th[:3, :3].T + Th[:3, 3]) @ C.T  # noqa: E731
    cj, cs = to_rest(hd["chain_joints"]), hd["chain_start"]
    chain_bones = []  # per chain: bone name of each segment
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    head_eb = arm_data.edit_bones[head_name]
    for c in range(len(cs) - 1):
        J = cj[cs[c]:cs[c + 1]]
        parent, bones = head_eb, []
        for s in range(len(J) - 1):
            eb = arm_data.edit_bones.new(f"Hair{c:02d}_{s:02d}")
            eb.head, eb.tail = Vector(J[s]), Vector(J[s + 1])
            if eb.length < 1e-4:
                eb.tail = eb.head + Vector((0, 0, -0.005))
            eb.align_roll(Vector(J[s] - J[0]) if s else Vector((0, -1, 0)))
            eb.parent, eb.use_connect = parent, s > 0
            parent = eb
            bones.append(eb.name)
        chain_bones.append(bones)
    bpy.ops.object.mode_set(mode="OBJECT")

    hmat = bpy.data.materials.new(f"{name}_Hair")
    hmat.use_nodes = True
    hnt = hmat.node_tree
    hbsdf = next(n for n in hnt.nodes if n.type == "BSDF_PRINCIPLED")
    hcol = hnt.nodes.new("ShaderNodeVertexColor")
    hcol.layer_name = "Col"
    hnt.links.new(hcol.outputs[0], hbsdf.inputs[0])
    hr = next((i for i in hbsdf.inputs if i.identifier == "Roughness"), None)
    if hr is not None:
        hr.default_value = 0.5
    v = to_rest(hd["pos"])
    me = bpy.data.meshes.new(f"{name}_Hair")
    me.from_pydata(v.tolist(), [], hd["idx"].reshape(-1, 3).tolist())
    me.update()
    ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    ca.data.foreach_set("color", np.concatenate([hd["color"], np.ones((len(v), 1), np.float32)], 1).ravel())
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    me.materials.append(hmat)
    ob = bpy.data.objects.new(f"{name}_Hair", me)
    scene.collection.objects.link(ob)
    ob.parent = arm_obj
    ob.modifiers.new("Armature", "ARMATURE").object = arm_obj
    # as hair.js: (1 - w) head + w (alpha segment + (1 - alpha) neighbour segment)
    ch, seg, seg2, w, alpha = hd["chain"], hd["seg"], hd["seg2"], hd["w"].astype(np.float64), hd["alpha"]
    on = (ch >= 0) & (w > 1e-4)
    head_w = np.where(on, 1 - w, 1.0)
    hg = ob.vertex_groups.new(name=head_name)
    full = np.flatnonzero(head_w > 1 - 1e-4)
    hg.add(full.tolist(), 1.0, "REPLACE")
    for i in np.flatnonzero((head_w > 1e-4) & (head_w <= 1 - 1e-4)):
        hg.add([int(i)], float(head_w[i]), "REPLACE")
    groups = {}
    for i in np.flatnonzero(on):
        for sg, share in ((seg[i], alpha[i]), (seg2[i], 1 - alpha[i])):
            if share * w[i] > 1e-4:
                bn = chain_bones[ch[i]][sg]
                g = groups.get(bn) or groups.setdefault(bn, ob.vertex_groups.new(name=bn))
                g.add([int(i)], float(share * w[i]), "ADD")
    print(f"hair: {len(v)} verts, {len(cs) - 1} chains, {sum(map(len, chain_bones))} bones, {int(on.sum())} verts on chains")

# ---------------------------------------------------------------- demo animations (data/anims/*.bvh, BONES-SEED)
from anim_bvh import ANIM_DIR, CLIPS, IN_PLACE, LOOPS, clip_world  # noqa: E402


def _fcurves_for(action, arm):
    """F-curve collection of `action` for `arm`: layered actions (Blender 4.4+) or legacy ones."""
    if hasattr(action, "layers"):
        slot = action.slots.new(id_type="OBJECT", name=arm.name)
        strip = action.layers.new("Layer").strips.new(type="KEYFRAME")
        return strip.channelbag(slot, ensure=True).fcurves, slot
    return action.fcurves, None


def add_clip(arm, clip, frame_start):
    """Bake one clip as an action on the armature's bones; returns (action, slot, frame count, fps)."""
    # joint world transforms of the clip on SOMA's bind (its local rotations are in SOMA's joint frames);
    # bake_world keys them relative to the A-pose rest
    W, fps = clip_world(ANIM_DIR / f"{clip}.bvh", soma_bind, names, in_place=(clip in IN_PLACE), loop=(clip in LOOPS))
    act, slot = bake_world(arm, W, f"{name}_{clip}", frame_start)
    return act, slot, len(W), fps


def bake_world(arm, W, act_name, frame_start):
    """Action keying the joints' world transforms W (F,J,4,4, package convention) on the armature's bones."""
    F = len(W)
    # deformation of each joint in Blender space, then pose-bone basis = rest^-1 parentM^-1 M rest
    M = np.einsum("ij,fnjk,nkl,lm->fnim", C4, W, np.linalg.inv(bind), C4.T)
    rest = np.array([np.array(b.matrix_local) for b in arm.data.bones])  # (J,4,4) armature space
    order = [arm.data.bones.find(n) for n in names]
    rest = rest[order]
    Mp = np.stack([M[:, parents[i]] if parents[i] != i and parents[i] >= 0 else np.broadcast_to(np.eye(4), (F, 4, 4))
                   for i in range(len(names))], 1)
    basis = np.linalg.inv(rest)[None] @ np.linalg.inv(Mp) @ M @ rest[None]
    act = bpy.data.actions.new(act_name)
    act.use_fake_user = True
    fcs, slot = _fcurves_for(act, arm)
    frames = frame_start + np.arange(F, dtype=np.float32)
    for i, n in enumerate(names):
        loc = basis[:, i, :3, 3]
        quat = np.array([Matrix(b[:3, :3].tolist()).to_quaternion()[:] for b in basis[:, i]])
        quat[1:] *= np.where((quat[1:] * quat[:-1]).sum(1) < 0, -1, 1)[:, None].cumprod(0)  # continuity
        pb = f'pose.bones["{n}"]'
        for path, vals in (("location", loc), ("rotation_quaternion", quat)):
            if path == "location" and n not in ("Root", "Hips") and np.abs(vals).max() < 1e-5:
                continue
            for k in range(vals.shape[1]):
                fc = fcs.new(f"{pb}.{path}", index=k, action_group=n) if slot is None else fcs.new(f"{pb}.{path}", index=k)
                fc.keyframe_points.add(F)
                fc.keyframe_points.foreach_set("co", np.stack([frames, vals[:, k]], 1).astype(np.float32).ravel())
                fc.keyframe_points.foreach_set("interpolation", np.full(F, 1, np.int32))  # LINEAR
                fc.update()
    return act, slot


for pbone in arm_obj.pose.bones:
    pbone.rotation_mode = "QUATERNION"
ad = arm_obj.animation_data_create()

# the display A-pose is the rest pose now: as a clip it is the identity, kept for engines that want an idle pose
# and as the .blend's opening action (the file opens in the rest pose rather than on a clip's frame)
apose, aslot = bake_world(arm_obj, bind[None], f"{name}_APose", 1)

anim_clips = [c for c in CLIPS if (ANIM_DIR / f"{c}.bvh").exists()]
start = 1
if anim_clips:
    for clip in anim_clips:
        act, slot, F, fps = add_clip(arm_obj, clip, start)
        tr = ad.nla_tracks.new()
        tr.name = clip
        st = tr.strips.new(clip, start, act)
        st.extrapolation = "NOTHING"  # default HOLD would freeze upper tracks over the others' frames
        if slot is not None and hasattr(st, "action_slot"):
            st.action_slot = slot
        print(f"anim {clip}: {F} frames @ {fps} fps, frames {start}-{start + F - 1}")
        start += F + 10
    scene.render.fps = fps
    scene.frame_start, scene.frame_end = 1, start - 11
# the A-pose as one more (one-frame) clip after the others, for engines that want it as an idle pose
tr = ad.nla_tracks.new()
tr.name = "APose"
st = tr.strips.new("APose", start, apose)
st.extrapolation = "NOTHING"
if aslot is not None and hasattr(st, "action_slot"):
    st.action_slot = aslot
# ... and active on top of the NLA tracks: the pose the scene shows (glTF default pose, .blend opening pose)
ad.action = apose
if aslot is not None and hasattr(ad, "action_slot"):
    ad.action_slot = aslot
scene.frame_set(1)

if "fbx" in formats:
    bpy.ops.export_scene.fbx(
        filepath=str(fbx_path), use_selection=False, object_types={"ARMATURE", "MESH"},
        add_leaf_bones=False, bake_anim=True, bake_anim_use_nla_strips=True,
        bake_anim_use_all_actions=False, bake_anim_force_startend_keying=True, bake_anim_simplify_factor=0.0,
        path_mode="COPY", embed_textures=True,
        mesh_smooth_type="FACE", use_armature_deform_only=False, primary_bone_axis="Y",
        secondary_bone_axis="X", axis_forward="-Z", axis_up="Y",
    )
    print("exported", fbx_path)
glb_path = str(Path(fbx_path).with_suffix(".glb"))
if "glb" in formats:
    try:
        try:  # each NLA track (walk / dance / ... / APose) -> one named glTF animation; nodes default to the A-pose
            bpy.ops.export_scene.gltf(filepath=glb_path, export_format="GLB", export_animations=True,
                                      export_animation_mode="NLA_TRACKS", export_force_sampling=True,
                                      export_anim_slide_to_zero=True, export_rest_position_armature=False)
        except TypeError as e:  # option names differ between exporter versions
            print("glTF animation options:", e)
            bpy.ops.export_scene.gltf(filepath=glb_path, export_format="GLB")
        print("exported", glb_path)
    except Exception as e:  # keep FBX even if glTF export options differ between versions
        print("glTF export failed:", e)


# ---------------------------------------------------------------- .blend: opens in the A-pose, textures beside it
# The <name>_APose action is active on top of the NLA tracks, so the file opens in the display A-pose; pick a clip
# in the Action editor, or clear the action to play the NLA tracks.
if "blend" in formats:
    ad.action = apose
    if aslot is not None and hasattr(ad, "action_slot"):
        ad.action_slot = aslot
    scene.frame_set(1)

    bpy.context.preferences.filepaths.save_version = 0  # no .blend1 next to the export
    blend_path = out_dir / f"{name}.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    bpy.ops.file.make_paths_relative()
    bpy.ops.wm.save_mainfile()
    print("saved", blend_path, "images:", [im.filepath for im in bpy.data.images if im.filepath])

if verify:
    # Re-import the FBX into a clean scene, pose it, render LOD0/1/2 side by side.
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    bpy.ops.import_scene.fbx(filepath=str(fbx_path))
    arm = next(o for o in scene.objects if o.type == "ARMATURE")
    meshes = sorted([o for o in scene.objects if o.type == "MESH"], key=lambda o: o.name)
    print("reimported:", arm.name, [(m.name, len(m.data.vertices), len(m.vertex_groups)) for m in meshes])
    arm.animation_data_clear()  # the manual test pose below, not the baked clips
    # pose
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="POSE")
    pb = arm.pose.bones
    for bn, ax, ang in (("LeftArm", "X", 60), ("RightForeArm", "X", -70), ("LeftLeg", "X", -45),
                        ("RightShin", "X", 60), ("Head", "Z", 25), ("Spine2", "X", 10)):
        if bn in pb:
            pb[bn].rotation_mode = "XYZ"
            setattr(pb[bn].rotation_euler, ax.lower(), math.radians(ang))
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    ev = meshes[0].evaluated_get(dg)
    pts = np.array([ev.matrix_world @ vv.co for vv in ev.to_mesh().vertices])
    lo, hi = pts.min(0), pts.max(0)
    ctr = (lo + hi) / 2
    cam_data = bpy.data.cameras.new("cam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = float(max(hi[2] - lo[2], hi[0] - lo[0]) * 1.15)
    cam = bpy.data.objects.new("cam", cam_data)
    scene.collection.objects.link(cam)
    ang = math.radians(25)
    cam.location = (ctr[0] + 6 * math.sin(ang), ctr[1] - 6 * math.cos(ang), ctr[2])
    cam.rotation_euler = (math.radians(90), 0, ang)
    scene.camera = cam
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.rotation_euler = (math.radians(50), math.radians(10), math.radians(30))
    scene.collection.objects.link(sun)
    eng = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
    scene.render.engine = "BLENDER_WORKBENCH" if "BLENDER_WORKBENCH" in eng else eng[0]
    try:
        scene.display.shading.color_type = "TEXTURE"
        scene.display.shading.light = "STUDIO"
    except Exception as e:
        print("shading:", e)
    scene.render.resolution_x, scene.render.resolution_y = 600, 700
    for k, m in enumerate(meshes):
        for mm in meshes:
            mm.hide_render = mm is not m
        scene.render.filepath = str(out_dir / f"verify_{name}_LOD{k}.png")
        bpy.ops.render.render(write_still=True)
    print("verify renders written")
