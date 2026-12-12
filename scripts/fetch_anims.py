"""Download the demo clips (SOMA BVH, BONES-SEED dataset via its public viewer) into data/anims/.

BONES-SEED is licensed separately (https://huggingface.co/datasets/bones-studio/seed, accept its terms).
blender_export.py bakes those found there (anim_bvh.CLIPS) into the exported .blend / FBX / GLB.
"""
import json
import urllib.request

from anim_bvh import ANIM_DIR

CLIPS = {  # name in the export -> BONES-SEED move filename (search: seed-viewer.bones.studio/api/storage_local/metadata/?query=<regex>)
    "idle": "neutral_idle_loop_002__A120",
    "walk": "walk_ff_loop_180_R_normal_pace_001__A443",
    "jog": "jog_ff_loop_180_R_slow_002__A447",
    "turn": "neutral_idle_turn_360_002__A120",
    "wave": "wave_two_hands_R_001__A533",
    "bow": "bow_R_001__A428",
    "thinking": "thinking_R_001__A405",
    "dance_disco": "dance_disco_fever_001__A464",
    "dance_floss": "dance_floss_002__A464",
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
