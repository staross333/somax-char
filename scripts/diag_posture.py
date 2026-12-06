"""Diagnose clip posture: is a forward slouch in the clip itself or from retargeting onto the fitted skeleton?

Plays a clip (a) on the fitted character (as the viewer does) and (b) on the clip's own BVH skeleton,
and prints torso / neck pitch and shoulder protraction for each, plus the character's bind pose.
usage: python diag_posture.py <package.npz> [clip ...]
"""
import sys

import numpy as np

from anim_bvh import ANIM_DIR, clip_world, parse_bvh

pkg = np.load(sys.argv[1])
clips = sys.argv[2:] or ["walk", "dance"]
names = [str(n) for n in pkg["joint_names"]]
bw = pkg["bind_world"].astype(np.float64)
par = pkg["parents"].astype(int)
ix = {n: i for i, n in enumerate(names)}
print("joints:", " ".join(names[:40]), "..." if len(names) > 40 else "")

# bind-local rotations: clip_world assumes these are identity (BVH zero pose == SOMA joint frames)
for n in ("Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head", "LeftShoulder", "LeftArm"):
    if n not in ix:
        continue
    i, p = ix[n], par[ix[n]]
    Lr = (np.linalg.inv(bw[p]) @ bw[i])[:3, :3] if p >= 0 and p != i else bw[i][:3, :3]
    ang = np.degrees(np.arccos(np.clip((np.trace(Lr) - 1) / 2, -1, 1)))
    print(f"bind-local rot {n:13s} {ang:6.2f} deg   world rot {np.degrees(np.arccos(np.clip((np.trace(bw[i][:3, :3]) - 1) / 2, -1, 1))):6.2f} deg")


def bvh_bind(path):
    """bind_world for the clip's own skeleton: BVH offsets, identity rotations (package naming)."""
    joints, _, _ = parse_bvh(path)
    world = {}
    for jt in joints:
        t = jt["offset"] * 0.01
        world[jt["name"]] = t if jt["parent"] < 0 else world[joints[jt["parent"]]["name"]] + t
    out = bw.copy()
    for n, i in ix.items():
        out[i] = np.eye(4)
        out[i][:3, 3] = world[n]
    return out


def metrics(W):
    """per-frame sagittal pitches (deg, + = leaning forward along +Z) and shoulder protraction (m)."""
    P = W[:, :, :3, 3]
    g = lambda n: P[:, ix[n]]
    neck = "Neck1" if "Neck1" in ix else "Neck"

    def pitch(a, b):
        v = g(b) - g(a)
        return np.degrees(np.arctan2(v[:, 2], v[:, 1]))
    arms = 0.5 * (g("LeftArm") + g("RightArm"))
    return dict(
        torso=pitch("Hips", neck),
        lowspine=pitch("Hips", "Chest"),
        upper=pitch("Chest", neck),
        neck=pitch(neck, "Head"),
        shoulders_fwd=(arms[:, 2] - g("Chest")[:, 2]),
        head_fwd=(g("Head")[:, 2] - g("Hips")[:, 2]),
    )


def show(tag, m):
    print(f"  {tag:22s} " + "  ".join(f"{k} {v.mean():+6.2f}" for k, v in m.items()))


print("\nbind pose (character):")
show("character bind", metrics(bw[None]))
for clip in clips:
    path = ANIM_DIR / f"{clip}.bvh"
    if not path.exists():
        print(f"\n{clip}: missing")
        continue
    bb = bvh_bind(path)
    print(f"\n{clip}:")
    Wc, _ = clip_world(path, bw, names)
    Wb, _ = clip_world(path, bb, names)
    show("on clip skeleton", metrics(Wb))
    show("on character", metrics(Wc))
    hp = Wc[:, ix["Hips"], :3, 3]
    d = hp[-1] - hp[0]
    print(f"  hips travel {np.round(d, 2)} m  (heading {np.degrees(np.arctan2(d[0], d[2])):+.1f} deg from +Z)")
    # per-joint: mean clip local rotation vs the character's bind-local rotation (what the clip overrides)
    for n in ("Spine1", "Spine2", "Chest", "Neck1", "Head", "LeftShoulder", "RightShoulder"):
        i, p = ix[n], par[ix[n]]
        Lb = (np.linalg.inv(bw[p]) @ bw[i])[:3, :3]
        Lc = (np.linalg.inv(Wc[:, p]) @ Wc[:, i])[:, :3, :3]
        dif = [np.degrees(np.arccos(np.clip((np.trace(Lb.T @ R) - 1) / 2, -1, 1))) for R in Lc]
        print(f"  {n:14s} clip local vs bind local: mean {np.mean(dif):5.1f} deg  max {np.max(dif):5.1f} deg")
