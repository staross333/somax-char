"""Download the demo clips (SOMA BVH, BONES-SEED dataset via its public viewer) into data/anims/.

BONES-SEED is licensed separately (https://huggingface.co/datasets/bones-studio/seed, accept its terms).
blender_export.py bakes every clip found there into the exported .blend / FBX / GLB.
"""
import json
import urllib.request

from anim_bvh import ANIM_DIR

CLIPS = {  # name in the export -> BONES-SEED move filename
    "idle": "neutral_idle_loop_002__A120",
    "walk": "walk_forward_loop_002__A041",
    "dance": "dance_breezy_001__A464",
}
URL = "https://seed-viewer.bones.studio/api/storage_local/somabvh/?bvhpath={}"

ANIM_DIR.mkdir(parents=True, exist_ok=True)
for name, move in CLIPS.items():
    with urllib.request.urlopen(URL.format(move), timeout=60) as r:
        d = json.load(r)
    (ANIM_DIR / f"{name}.bvh").write_text(d["tree"], newline="\n")
    print(f"{name}: {move} ({len(d['tree']) / 1e6:.1f} MB)")
