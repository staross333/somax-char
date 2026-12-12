"""SOMA BVH clips (BONES-SEED, data/anims/*.bvh) -> per-frame joint world transforms on a fitted character.

The BVH channels are SOMA local joint rotations (same joint frames as the package's bind pose), so a clip
plays on any fitted identity by keeping the character's own bone offsets and taking the clip's local
rotations; the hips translation is scaled by the ratio of hip heights.
Pure numpy so both the Blender exporter and command-line checks can use it.
"""
import re
from pathlib import Path

import numpy as np

ANIM_DIR = Path(__file__).resolve().parent.parent / "data" / "anims"
CLIPS = ("idle", "walk", "jog", "turn", "wave", "bow", "thinking", "dance_disco", "dance_floss")
IN_PLACE = ("walk", "jog")  # locomotion loops: ground travel removed so they play on the spot
LOOPS = ("idle", "walk", "jog")  # trimmed to the best-matching cycle so they wrap without a pop
REST_JOINTS = ("LeftEye", "RightEye")  # local rotation from the character's bind pose, not from the clip


def parse_bvh(path):
    txt = Path(path).read_text()
    head, motion = txt.split("MOTION", 1)
    names, parents, offsets, chans = [], [], [], []
    stack = []
    for line in head.splitlines():
        t = line.split()
        if not t:
            continue
        if t[0] in ("ROOT", "JOINT"):
            names.append(t[1])
            parents.append(stack[-1] if stack else -1)
            offsets.append(None)
            chans.append([])
        elif t[0] == "End":
            names.append(None)  # end site: parsed for nesting only
            parents.append(stack[-1])
            offsets.append(None)
            chans.append([])
        elif t[0] == "{":
            stack.append(len(names) - 1)
        elif t[0] == "}":
            stack.pop()
        elif t[0] == "OFFSET":
            offsets[stack[-1]] = np.array(t[1:4], float)
        elif t[0] == "CHANNELS":
            chans[stack[-1]] = t[2:]
    lines = motion.strip().splitlines()
    dt = float(re.search(r"Frame Time:\s*([\d.eE+-]+)", motion).group(1))
    data = np.array([l.split() for l in lines[2:] if l.strip()], np.float64)
    keep = [i for i, n in enumerate(names) if n is not None]
    remap = {old: new for new, old in enumerate(keep)}
    col, cols = 0, []
    for i in range(len(names)):
        cols.append(col)
        col += len(chans[i])
    joints = []
    for i in keep:
        p = parents[i]
        joints.append(dict(name=names[i], parent=remap.get(p, -1), offset=offsets[i],
                           chans=chans[i], col=cols[i]))
    return joints, data, dt


def _rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    R = np.zeros(a.shape + (3, 3))
    i, j = {"X": (1, 2), "Y": (2, 0), "Z": (0, 1)}[axis]
    k = 3 - i - j
    R[..., k, k] = 1
    R[..., i, i], R[..., i, j], R[..., j, i], R[..., j, j] = c, -s, s, c
    return R


def clip_world(path, bind_world, names, fps=30, in_place=False, loop=False):
    """(F,J,4,4) world joint transforms (package convention: Y-up metres, column vectors) for the
    package's joints `names`, playing `path` on a skeleton whose rest is `bind_world`.
    in_place: remove the clip's average ground travel (walks stay centred for previewing).
    loop: trim to the smoothest-wrapping cycle (best_loop); the last frame is the one before the wrap."""
    joints, data, dt = parse_bvh(path)
    step = max(1, int(round(1.0 / (fps * dt))))
    data = data[::step]
    F, J = len(data), len(names)
    bvh_idx = {j["name"]: k for k, j in enumerate(joints)}
    missing = [n for n in names if n not in bvh_idx]
    if missing:
        raise ValueError(f"{path}: joints missing from clip: {missing[:8]}")
    pidx = {}
    for k, n in enumerate(names):
        pidx[n] = k
    bw = bind_world.astype(np.float64)
    # character's local rest transforms (parent from the BVH hierarchy == SOMA hierarchy)
    hips_bvh = joints[bvh_idx["Hips"]]["offset"][1] * 0.01
    hips_char = bw[pidx["Hips"], 1, 3] - (bw[pidx["Root"], 1, 3] if "Root" in pidx else 0.0)
    tscale = hips_char / hips_bvh
    world = np.zeros((F, len(joints), 4, 4))
    for k, jt in enumerate(joints):
        R = np.broadcast_to(np.eye(3), (F, 3, 3)).copy()
        pos = None
        for c, ch in enumerate(jt["chans"]):
            v = data[:, jt["col"] + c]
            if ch.endswith("rotation"):
                R = R @ _rot(ch[0], v)
            else:
                pos = np.zeros((F, 3)) if pos is None else pos
                pos[:, "XYZ".index(ch[0])] = v
        n, p = jt["name"], jt["parent"]
        ci = pidx.get(n)
        if n in REST_JOINTS and ci is not None and p >= 0 and joints[p]["name"] in pidx:
            # the mocap's eye neutral is ~14 deg off the character's (eyes rolled up): keep them where the fit put them
            R = np.broadcast_to((np.linalg.inv(bw[pidx[joints[p]["name"]]]) @ bw[ci])[:3, :3], (F, 3, 3))
        if pos is not None and n != "Root":
            t = pos * 0.01 * tscale
        elif ci is not None and p >= 0 and joints[p]["name"] in pidx:
            pc = pidx[joints[p]["name"]]
            t = np.broadcast_to((np.linalg.inv(bw[pc]) @ bw[ci])[:3, 3], (F, 3))
        else:
            t = np.broadcast_to(jt["offset"] * 0.01 * tscale, (F, 3))
            if pos is not None:
                t = pos * 0.01 * tscale
        L = np.zeros((F, 4, 4))
        L[:, :3, :3], L[:, :3, 3], L[:, 3, 3] = R, t, 1
        world[:, k] = L if p < 0 else world[:, p] @ L
    world = world[:, [bvh_idx[n] for n in names]]
    if in_place:  # subtract the hips' ground path smoothed over ~1 s (keeps the stride sway and bob)
        hips = world[:, pidx["Hips"], :3, 3]
        k = fps // 2
        # odd reflection at the ends continues the travel instead of stalling the average there
        pad = np.concatenate([2 * hips[0] - hips[k:0:-1], hips, 2 * hips[-1] - hips[-2:-k - 2:-1]])
        drift = np.stack([np.convolve(pad[:, c], np.ones(2 * k + 1) / (2 * k + 1), "valid") for c in range(3)], 1)
        drift[:, 1] = 0
        world[:, :, :3, 3] -= drift[:, None]  # hips start (and stay on average) above the origin
        # face +Z on average (takes are shot in any direction): turn about Y by the hips' mean heading
        hi = pidx["Hips"]
        fwd = (world[:, hi, :3, :3] @ bw[hi, :3, :3].T)[:, :, 2]  # hips rotation from bind, applied to +Z
        f = fwd.mean(0)
        yaw = np.arctan2(f[0], f[2])
        c, s = np.cos(-yaw), np.sin(-yaw)
        Ry = np.eye(4)
        Ry[[0, 0, 2, 2], [0, 2, 0, 2]] = c, s, -s, c
        world = Ry @ world
    if loop:
        a, b = best_loop(world, names, fps)
        world = world[a:b + 1].copy()
        # spread the leftover ground offset between the ends over the cycle so the wrap doesn't jump
        hips = world[:, names.index("Hips"), :3, 3]
        res = (hips[-1] - hips[0]) * [1, 0, 1] if in_place else np.zeros(3)
        world[:, :, :3, 3] -= np.linspace(0, 1, len(world))[:, None, None] * res
        world = world[:-1]
    return world, fps


def best_loop(world, names, fps, min_s=1.0):
    """Frames [a, b) whose wrap b -> a is the smoothest: pose (joint positions in the hips frame, plus hips
    height) and its velocity at frame b closest to frame a. Cycles of at least min_s seconds; the longest
    of the near-best candidates wins, so a clip keeps several cycles when they match equally well."""
    hi = names.index("Hips")
    body = [i for i, n in enumerate(names) if n != "Root"]
    Hinv = np.linalg.inv(world[:, hi])
    P = np.einsum("fab,fjb->fja", Hinv[:, :3, :3], world[:, body][..., :3, 3] - world[:, hi, None, :3, 3])
    P = np.concatenate([P, world[:, hi, None, :3, 3] * [0, 1, 0]], 1).reshape(len(world), -1)
    V = np.gradient(P, axis=0) * fps
    F, m = len(world), int(min_s * fps)
    if F < m + 2:
        return 0, F
    D = (np.linalg.norm(P[:, None] - P[None], axis=2) + 0.1 * np.linalg.norm(V[:, None] - V[None], axis=2))
    D[np.triu(np.ones((F, F), bool), m) == 0] = np.inf  # only b >= a + m
    best = D.min()
    a, b = max(zip(*np.nonzero(D <= best * 1.15 + 1e-3)), key=lambda ab: ab[1] - ab[0])
    return int(a), int(b)
