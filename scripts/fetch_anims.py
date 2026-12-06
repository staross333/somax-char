"""Download the demo clips (SOMA BVH, BONES-SEED dataset via its public viewer) into data/anims/.

BONES-SEED is licensed separately (https://huggingface.co/datasets/bones-studio/seed, accept its terms).
blender_export.py bakes every clip found there into the exported .blend / FBX / GLB.
"""
import json
import urllib.request

from anim_bvh import ANIM_DIR

CLIPS = {  # name in the export -> BONES-SEED move filename
    "walk": "walk_forward_loop_002__A041",
    "dance": "dance_breezy_001__A464",
    "dance_jazz": "dance_jazz_hands_002__A464_M",
    "dance_party": "dance_party_hips_004__A465_M",
    "sweep": "sweep_floor_front_walk_R_003__A326_M",
    "walk_stop_turn": "walk_ff_stop_180_R_003__A062",
    "legs_shake": "legs_relax_002__A405",
    "squat": "squat_003__A362_M",
    "box_jump": "box_jump_on_180_001__A359_M",
}
URL = "https://seed-viewer.bones.studio/api/storage_local/somabvh/?bvhpath={}"

ANIM_DIR.mkdir(parents=True, exist_ok=True)
for name, move in CLIPS.items():
    out = ANIM_DIR / f"{name}.bvh"
    if out.exists():
        continue
    try:
        with urllib.request.urlopen(URL.format(move), timeout=60) as r:
            d = json.load(r)
    except urllib.error.HTTPError as e:
        print(f"{name}: {move} FAILED ({e.code})")
        continue
    out.write_text(d["tree"], newline="\n")
    print(f"{name}: {move} ({len(d['tree']) / 1e6:.1f} MB)")
