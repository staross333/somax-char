"""Check an exported GLB against the display A-pose rest (display_pose.rebind_arrays) of its fit package.

The export is bound in the A-pose: its inverse bind matrices must be inv(apose_bind_world), its default node pose
the rest (identity skin matrices), its LOD0 vertices the package's A-pose rest mesh, and a clip's frame the clip
played on SOMA's bind (same joint world transforms). Lists the animations.
usage: python scripts/check_glb_pose.py <file.glb> <package.npz> [amount]
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import display_pose as dp  # noqa: E402

glb = Path(sys.argv[1]).read_bytes()
amount = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
jlen = struct.unpack_from("<I", glb, 12)[0]
gl = json.loads(glb[20:20 + jlen])
bin_ = glb[20 + jlen + 8:]


def accessor(i):
    a = gl["accessors"][i]
    bv = gl["bufferViews"][a["bufferView"]]
    n = {"SCALAR": 1, "VEC3": 3, "VEC4": 4, "MAT4": 16}[a["type"]]
    off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    return np.frombuffer(bin_, np.float32, a["count"] * n, off).reshape(a["count"], n)


def local(nd):
    if "matrix" in nd:
        return np.array(nd["matrix"], np.float64).reshape(4, 4).T
    M = np.eye(4)
    x, y, z, w = nd.get("rotation", [0, 0, 0, 1])
    M[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    M[:3, :3] = M[:3, :3] * np.array(nd.get("scale", [1, 1, 1]))[None]
    M[:3, 3] = nd.get("translation", [0, 0, 0])
    return M


nodes = gl["nodes"]
parent = {c: i for i, nd in enumerate(nodes) for c in nd.get("children", [])}
world = {}


def wmat(i):
    if i not in world:
        world[i] = (wmat(parent[i]) if i in parent else np.eye(4)) @ local(nodes[i])
    return world[i]


skin = gl["skins"][0]
ibm = accessor(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1).astype(np.float64)
pkg = np.load(sys.argv[2])
bw, par, names, corr = dp.load_for_package(sys.argv[2])
rb = dp.rebind_arrays(pkg, corr, amount)
A = rb["apose_bind_world"].astype(np.float64)
err_ibm, err_rest = [], []
for k, ni in enumerate(skin["joints"]):
    n = nodes[ni]["name"]
    if n not in names:
        continue
    j = names.index(n)
    # the inverse bind matrix maps a vertex to the bone's frame: compare where it sends the joint origin and axes
    err_ibm.append((np.abs(np.linalg.inv(ibm[k])[:3, 3] - A[j, :3, 3]).max(), n))
    err_rest.append((np.abs(wmat(ni) @ ibm[k] - np.eye(4)).max(), n))
err_ibm.sort(reverse=True)
err_rest.sort(reverse=True)
print(f"joints compared: {len(err_ibm)}")
print(f"  bind joint positions vs apose_bind_world: max {err_ibm[0][0]*1000:.3f} mm ({err_ibm[0][1]})")
print(f"  default pose skin matrices vs identity (rest = A-pose): max {err_rest[0][0]:.5f} ({err_rest[0][1]})")

# LOD0 vertices = the package's A-pose rest mesh (glTF splits vertices on UV seams: nearest-point both ways)
from scipy.spatial import cKDTree  # noqa: E402

lod0 = next((m for m in gl["meshes"] if m["name"].endswith("LOD0")), None)
if lod0:
    P = np.concatenate([accessor(p["attributes"]["POSITION"]) for p in lod0["primitives"]]).astype(np.float64)
    R = rb["apose_mid_verts"].astype(np.float64)
    d1 = cKDTree(R).query(P)[0]
    d2 = cKDTree(P).query(R)[0]
    print(f"  LOD0 vertices vs apose_mid_verts: max {max(d1.max(), d2.max())*1000:.3f} mm")
print("animations:", [a["name"] for a in gl.get("animations", [])])

# a clip's first frame: the same skinning as the clip played on SOMA's bind and its rest mesh. Joint world
# transforms are unchanged, so S_glb = W @ inv(A) must equal W @ inv(A) built from the clip (relative to Hips,
# independent of the clip's overall placement: slide_to_zero / in-place)
from anim_bvh import ANIM_DIR, clip_world  # noqa: E402

anim = next((a for a in gl.get("animations", []) if a["name"] == "walk"), None)
if anim:
    over = {}
    for ch in anim["channels"]:
        smp = anim["samplers"][ch["sampler"]]
        val = accessor(smp["output"])[0]
        over.setdefault(ch["target"]["node"], {})[ch["target"]["path"]] = val.tolist()
    world.clear()
    for i, o in over.items():
        nodes[i] = dict(nodes[i], **o)
    W, _ = clip_world(ANIM_DIR / "walk.bvh", bw, names, in_place=True, loop=True)
    S_clip = W[0] @ np.linalg.inv(A)
    root = names.index("Hips")
    k_root = [k for k, ni in enumerate(skin["joints"]) if nodes[ni]["name"] == "Hips"][0]
    Sh = wmat(skin["joints"][k_root]) @ ibm[k_root]
    worst = 0.0
    for k, ni in enumerate(skin["joints"]):
        n = nodes[ni]["name"]
        if n in names:
            a = np.linalg.inv(Sh) @ wmat(ni) @ ibm[k]
            b = np.linalg.inv(S_clip[root]) @ S_clip[names.index(n)]
            worst = max(worst, np.abs(a - b).max())
    print(f"walk frame 0, relative to Hips: max |GLB - clip joint transforms on the A-pose bind| {worst:.4f}")
    # and the posed mesh vs the clip on SOMA's original bind and rest (what the viewer plays)
    Wm = pkg["mid_weights"].astype(np.float64)
    pose_of = lambda V, S: np.einsum("vj,jab,vb->va", Wm, S[:, :3, :], np.c_[V, np.ones(len(V))])  # noqa: E731
    old = pose_of(pkg["mid_verts"].astype(np.float64), W[0] @ np.linalg.inv(bw))
    new = pose_of(rb["apose_mid_verts"].astype(np.float64), S_clip)
    d = np.linalg.norm(old - new, axis=1)
    print(f"walk frame 0 mesh, A-pose rebind vs SOMA bind: mean {d.mean()*1000:.2f} mm, p99 "
          f"{np.percentile(d, 99)*1000:.2f} mm, max {d.max()*1000:.1f} mm (linear skinning twice vs once)")
