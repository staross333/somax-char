"""Sanity checks for anim_bvh: BVH rest offsets vs package bind-local translations, and the posed clip."""
import sys

import numpy as np

from anim_bvh import ANIM_DIR, clip_world, parse_bvh

pkg = np.load(sys.argv[1])
names = [str(n) for n in pkg["joint_names"]]
bw = pkg["bind_world"].astype(np.float64)
par = pkg["parents"].astype(int)
joints, data, dt = parse_bvh(ANIM_DIR / "idle.bvh")
bj = {j["name"]: j for j in joints}
print("bvh joints", len(joints), "pkg joints", len(names), "missing", [n for n in names if n not in bj])
for n in ("Hips", "Spine1", "Chest", "Head", "LeftArm", "LeftForeArm", "LeftLeg", "LeftShin", "LeftEye"):
    i = names.index(n)
    p = par[i]
    loc = (np.linalg.inv(bw[p]) @ bw[i])[:3, 3] if p != i and p >= 0 else bw[i][:3, 3]
    print(f"{n:12s} bvh {np.round(bj[n]['offset'] * 0.01, 3)}  pkg-local {np.round(loc, 3)}  chans {bj[n]['chans'][:3]}")
# rest rotations of the clip's first frame vs bind-local rotations (should be close in a standing idle)
for clip in ("idle", "walk", "dance"):
    W, fps = clip_world(ANIM_DIR / f"{clip}.bvh", bw, names)
    hip = W[:, names.index("Hips"), :3, 3]
    feet = np.minimum(W[:, names.index("LeftFoot"), 1, 3], W[:, names.index("RightFoot"), 1, 3])
    head = W[:, names.index("Head"), :3, 3]
    print(f"{clip}: {len(W)} frames @{fps}  hips start {np.round(hip[0], 2)} end {np.round(hip[-1], 2)}  "
          f"min foot y {feet.min():.3f}  head y {head[:, 1].mean():.2f} (bind {bw[names.index('Head'), 1, 3]:.2f})")
