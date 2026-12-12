"""SOMA scan-fit web app. Stdlib HTTP server; GPU work runs in background threads.

Routes
  GET  /                         -> web UI
  PUT  /api/upload?name=x.glb    -> raw file body, returns {"id"}
  PUT  /api/jobs/<id>/face?view=front|profile&name=x.png -> raw image body for the frommhr face reader
  GET  /api/face-presets         -> {"presets":[{folder,name,front,profile}], "folders":[{path,default,exists,count}]}
                                    (<name>_front + <name>_side|_profile pictures in data/Faces and added folders)
  GET  /api/face-presets/img?folder=<i>&file=<n> -> a preset picture
  POST /api/face-folders         -> {"path"} adds a preset folder, {"path","remove":true} removes one
  POST /api/jobs/<id>/face-preset -> {"folder","name"}: copy that pair in as the job's face pictures
  POST /api/jobs/<id>/fit        -> {"height","fit_size","quality","smoothness",...,"use_face"}
  POST /api/jobs/<id>/refine     -> same body; detail stage only, on the saved body fit
  POST /api/jobs/<id>/face       -> same body; like refine with the face pictures, but fails (keeping the
                                    current result) when the face can't be read
  POST /api/jobs/<id>/bake       -> {"tex_res"}: texture + eyeballs, without exporting
  GET  /api/jobs/<id>/textured   -> UV-split mesh + eyeballs to show the baked texture (scripts/preview.py)
  GET  /api/jobs/<id>/skincolor  -> {"stats": face/body skin colours (scripts/skin_match.py), "params": saved match}
  POST /api/jobs/<id>/skincolor  -> {"mode":"blend","t"} | {"mode":"custom","lab"} | {"mode":null}: match the
                                    face and body skin colours in albedo.png (kept for later bakes)
  POST /api/jobs/<id>/stop
  POST /api/jobs/<id>/export     -> {"tex_res","name"}
  GET  /api/jobs/<id>            -> status json
  GET  /api/jobs/<id>/frame      -> latest fit vertices (float32 LE, Vx3); header X-Frame-Id
  GET  /api/jobs/<id>/faces      -> int32 triangles (Fx3)
  GET  /api/jobs/<id>/rest       -> float32 rest-pose vertices
  GET  /api/jobs/<id>/pose?amount= -> display A-pose skinning matrices (scripts/display_pose.py), /anim format
  POST /api/jobs/<id>/pose       -> {"amount"}: save the A-pose correction strength (used by the export)
  GET  /api/jobs/<id>/dist       -> float32 (V) signed distance fit -> scan of the last fit's mid mesh, metres (NaN: not fitted)
  GET  /api/jobs/<id>/file/<n>   -> download a result file
  GET  /api/hairs                -> HairDeck hair files in data/hair
  GET  /api/jobs/<id>/hair/<n>?size=&up=&forward=&collide= -> that hair fitted on the job's head (see scripts/hair.py)
"""
import json
import mimetypes
import os
import re
import subprocess
import sys
import tempfile
import threading
import traceback
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
WEB = Path(__file__).resolve().parent / "web"
JOBS = ROOT / "jobs"
JOBS.mkdir(exist_ok=True)
sys.path.insert(0, str(SCRIPTS))
os.chdir(SCRIPTS)  # fit modules use relative imports of each other

BLENDER_CFG = ROOT / "data" / "blender.json"  # Blender path set from the UI ("set Blender path")
EXPORT_FORMATS = ("fbx", "glb", "blend")
PY = sys.executable
GPU_LOCK = threading.Lock()
BUSY = ("queued", "fitting", "baking", "exporting")
ALLOWED_EXT = {".glb", ".obj", ".ply", ".stl"}
ALLOWED_IMG = {".png", ".jpg", ".jpeg", ".webp"}
MAX_IMG_BYTES = 50 << 20
FACES_DEFAULT = ROOT / "data" / "Faces"
FACE_FOLDERS_CFG = ROOT / "data" / "face_folders.json"  # extra preset folders added from the UI
# <name>_<view>[_<variant>]: the variant (e.g. "relight", "albedo") is part of the preset's name
_PRESET_RE = re.compile(r"(.+)_(front|side|profile)(?:_(.+))?", re.I)


def face_folders():
    """Preset folders: data/Faces first, then the ones added in the UI."""
    try:
        extra = json.loads(FACE_FOLDERS_CFG.read_text())["folders"]
    except (OSError, ValueError, KeyError, TypeError):
        extra = []
    return [str(FACES_DEFAULT)] + [f for f in extra if Path(f) != FACES_DEFAULT]


BLENDER_DEFAULTS = tuple(Path(rf"{d}:\Program Files\Blender Foundation\Blender 5.2\blender.exe") for d in "CD")


def blender_path():
    """blender.exe: the path set in the UI, else the BLENDER env var, else the usual install folder (C:, then D:)."""
    try:
        p = json.loads(BLENDER_CFG.read_text())["path"]
        if p:
            return p
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return os.environ.get("BLENDER") or str(next((p for p in BLENDER_DEFAULTS if p.is_file()), BLENDER_DEFAULTS[0]))


def blender_found(p=None):
    p = Path(p or blender_path())
    return p.is_file()


def save_blender_path(p):
    BLENDER_CFG.parent.mkdir(parents=True, exist_ok=True)
    BLENDER_CFG.write_text(json.dumps({"path": p}, indent=1))


def save_face_folders(folders):
    FACE_FOLDERS_CFG.parent.mkdir(parents=True, exist_ok=True)
    FACE_FOLDERS_CFG.write_text(json.dumps({"folders": folders[1:]}, indent=1))


def face_presets():
    """Face picture pairs <name>_front + <name>_side (or _profile) in each preset folder, rescanned per call.
    A tag after the view (<name>_front_relight + <name>_side_relight) makes a separate preset <name>_relight."""
    out = []
    for i, folder in enumerate(face_folders()):
        d = Path(folder)
        if not d.is_dir():
            continue
        pairs = {}
        for f in sorted(d.iterdir()):
            m = _PRESET_RE.fullmatch(f.stem)
            if m and f.suffix.lower() in ALLOWED_IMG and f.is_file():
                name = m.group(1) + (f"_{m.group(3)}" if m.group(3) else "")
                pairs.setdefault(name, {})["front" if m.group(2).lower() == "front" else "profile"] = f.name
        out += [dict(folder=i, name=n, front=v["front"], profile=v["profile"])
                for n, v in sorted(pairs.items()) if len(v) == 2]
    return out


def find_preset(folder, name):
    return next((p for p in face_presets() if p["folder"] == folder and p["name"] == name), None)


def store_face(job, view, data, ext):
    """Save a face picture into the job folder as face_<view><ext> (replacing the previous one)."""
    for old in job.dir.glob(f"face_{view}.*"):
        old.unlink()
    dst = job.dir / f"face_{view}{ext}"
    dst.write_bytes(data)
    job.face_paths[view] = str(dst)
    job.add_log(f"face {view} picture {len(data)/1e6:.1f} MB")


class Job:
    def __init__(self, jid, scan_path):
        self.id = jid
        self.dir = JOBS / jid
        self.scan_path = scan_path
        self.face_paths = {}  # "front"/"profile" pictures for the face reader (optional)
        self.face_used = False  # the last fit grafted the read head: export projects its colour too
        self.status = "uploaded"  # uploaded|queued|fitting|fitted|exporting|done|error|stopped
        self.stage = ""
        self.step = 0
        self.total = 1
        self.log = []
        self.metrics = {}
        self.frame_id = 0
        self.frame = None
        self.frame_lod = "mid"
        self.faces = None
        self.rest = None
        self.rest_id = 0  # bumped with every new rest mesh, so the page knows when to rebuild it
        self.scan_scale = None
        self.stats = None
        self.files = []
        self.stop = False
        self.lock = threading.Lock()

    def add_log(self, line):
        with self.lock:
            self.log.append(line)
            self.log = self.log[-300:]

    def to_json(self):
        with self.lock:
            return dict(id=self.id, status=self.status, stage=self.stage, step=self.step, total=self.total,
                        log=self.log[-60:], metrics=self.metrics, frame_id=self.frame_id,
                        has_faces=self.faces is not None, has_rest=self.rest is not None,
                        rest_id=self.rest_id, texture=_texture_stamp(self.dir),
                        can_refine=(self.dir / "fit" / "coarse.npz").exists(),
                        scan_scale=self.scan_scale, stats=self.stats, files=self.files,
                        skin_available=_skin_available(self.dir),
                        scan_name=Path(self.scan_path).name, face_views=sorted(self.face_paths))


JOBS_BY_ID: dict[str, Job] = {}


def _texture_stamp(job_dir: Path):
    """Id of the baked texture, or None when there is none for the current fit (a later fit makes it stale)."""
    albedo, pkg = job_dir / "fit" / "albedo.png", job_dir / "fit" / "package.npz"
    try:
        stamp = albedo.stat().st_mtime_ns
        return str(stamp) if stamp >= pkg.stat().st_mtime_ns else None
    except OSError:
        return None


def _skin_available(job_dir: Path):
    import skin_match
    return skin_match.available(job_dir / "fit")


def apply_skin_match(job: Job):
    """Re-apply the saved skin colour match to a fresh face bake (albedo_raw.png -> albedo.png)."""
    import skin_match
    params = load_meta(job.dir).get("skin_match")
    if params and skin_match.available(job.dir / "fit"):
        try:
            tgt = skin_match.apply(job.dir / "fit", params)
            job.add_log(f"[skin] matched to Lab {tgt}")
        except Exception as e:  # noqa: BLE001 - keep the unmatched texture rather than fail the bake
            job.add_log(f"[skin] match skipped: {e}")


# ------------------------------------------------------------------ projects (job folders on disk)
# jobs/<id>/job.json keeps what the folder can't tell by itself: original scan name, last fit settings,
# final fit stats, whether the face was grafted, last export name / texture size.

def load_meta(d: Path) -> dict:
    try:
        return json.loads((d / "job.json").read_text())
    except (OSError, ValueError):
        return {}


def save_meta(job: Job, **kw):
    meta = load_meta(job.dir)
    meta.update(kw)
    (job.dir / "job.json").write_text(json.dumps(meta, indent=1))


def clean_hair(h):
    """Hair settings from the page -> what job.json keeps (None: no hair). Fit values are clamped like /hair."""
    if not isinstance(h, dict) or not h.get("name"):
        return None

    def num(key, default, lo, hi):
        try:
            return min(max(float(h.get(key, default)), lo), hi)
        except (TypeError, ValueError):
            return default
    return dict(name=str(h["name"]), size=num("size", 1.0, 0.6, 1.5), up=num("up", 0.0, -0.1, 0.1),
                forward=num("forward", 0.0, -0.1, 0.1), collide=bool(h.get("collide", True)),
                # viewer-only (spring simulation), restored with the project
                physics=bool(h.get("physics", True)), stiffness=num("stiffness", 0.0, -3, 3),
                gravity=num("gravity", 0.8, 0, 1.5))


def _scan_file(d: Path):
    return next((f for f in sorted(d.glob("scan.*")) if f.suffix.lower() in ALLOWED_EXT), None)


def list_projects():
    out = []
    for d in JOBS.iterdir():
        scan = _scan_file(d) if d.is_dir() else None
        if scan is None:
            continue
        meta = load_meta(d)
        fit, exp = d / "fit", d / "export"
        stamps = [p.stat().st_mtime for p in (d, fit, exp, fit / "package.npz") if p.exists()]
        live = JOBS_BY_ID.get(d.name)
        out.append(dict(id=d.name, scan_name=meta.get("scan_name", scan.name), modified=max(stamps),
                        fitted=(fit / "package.npz").exists(), exported=_has_export(d),
                        faces=len(list(d.glob("face_front.*"))) + len(list(d.glob("face_profile.*"))),
                        name=meta.get("export", {}).get("name"), status=live.status if live else None))
    return sorted(out, key=lambda p: -p["modified"])


def _has_export(d: Path):
    exp = d / "export"
    return exp.is_dir() and any(f.suffix in {".fbx", ".glb", ".blend"} for f in exp.iterdir())


def open_job(jid: str) -> Job:
    """Job for an existing folder: rebuilt from its files (fit result, export, face pictures) unless live."""
    if jid in JOBS_BY_ID:
        return JOBS_BY_ID[jid]
    d = JOBS / jid
    scan = _scan_file(d) if re.fullmatch(r"\w+", jid) and d.is_dir() else None
    if scan is None:
        raise FileNotFoundError(jid)
    import numpy as np
    meta = load_meta(d)
    job = Job(jid, str(scan))
    for view in ("front", "profile"):
        f = next(iter(sorted(d.glob(f"face_{view}.*"))), None)
        if f is not None and f.suffix.lower() in ALLOWED_IMG:
            job.face_paths[view] = str(f)
    fit = d / "fit"
    if (fit / "package.npz").exists():
        pkg = np.load(fit / "package.npz")
        job.faces = _soma_faces()
        job.rest = pkg["mid_verts"].astype(np.float32).tobytes()
        if "posed_mid" in pkg.files:  # the fit over the scan, as the last live frame showed it
            job.frame, job.frame_lod, job.frame_id = pkg["posed_mid"].astype(np.float32).tobytes(), "mid", 1
        if (fit / "params.npz").exists():
            job.scan_scale = float(np.load(fit / "params.npz")["scan_scale"])
        job.stats = meta.get("stats")
        job.face_used = meta.get("face_used", (fit / "face.json").exists())
        job.status = "done" if _has_export(d) else "fitted"
    job.files = _list_files(job)
    job.add_log(f"opened project {jid} ({meta.get('scan_name', scan.name)})")
    JOBS_BY_ID[jid] = job
    return job


# ------------------------------------------------------------------ workers

def read_face(job: Job):
    """frommhr head coefficients from the job's front + profile pictures.
    Cached in fit/face.json while the pictures are unchanged."""
    fit_dir = job.dir / "fit"
    fit_dir.mkdir(parents=True, exist_ok=True)
    out = fit_dir / "face.json"
    front, profile = job.face_paths["front"], job.face_paths["profile"]
    newest = max(Path(front).stat().st_mtime, Path(profile).stat().st_mtime)
    if out.exists() and out.stat().st_mtime >= newest:
        job.add_log("[face] using cached reading")
        return json.loads(out.read_text())["mhr_head"]
    job.stage = "face"
    # read into a scratch folder: a failed reading must leave the previous face.json and crops, which the
    # current fit (and its texture bake) still use
    with tempfile.TemporaryDirectory(dir=fit_dir) as tmp:
        run_logged(job, [PY, "-W", "ignore", str(SCRIPTS / "face_reader.py"), front, profile,
                         str(Path(tmp) / out.name), "--work", tmp], cwd=str(SCRIPTS))
        for f in Path(tmp).iterdir():
            f.replace(fit_dir / f.name)
    return json.loads(out.read_text())["mhr_head"]


def fit_worker(job: Job, height, quality, smoothness, symmetry, face_detail, remove_internal, detail_only=False,
               use_face=False, require_face=False, fit_size=None):
    job.status = "queued"
    job.add_log("waiting for GPU..." + (" (face only)" if require_face else " (detail-only refine)" if detail_only else ""))
    with GPU_LOCK:
        job.status = "fitting"
        try:
            import fit_scan  # imported lazily (torch/warp startup)

            face_coeffs = None
            if use_face and len(job.face_paths) == 2:
                try:
                    face_coeffs = read_face(job)
                except Exception as e:  # noqa: BLE001 - the body fit goes on without the face
                    if require_face:
                        raise RuntimeError(f"face reading failed, the current fit is unchanged: {e}") from e
                    job.add_log(f"[face] reading failed, fitting without it: {e}")

            def on_progress(p):
                with job.lock:
                    job.stage, job.step, job.total = p["stage"], p["step"], p["total"]
                    if p["metrics"]:
                        job.metrics = p["metrics"]
                        if "scan_scale" in p["metrics"]:
                            job.scan_scale = p["metrics"]["scan_scale"]
                    if p["verts"] is not None:
                        job.frame = p["verts"].tobytes()
                        job.frame_lod = p.get("lod", "mid")
                        job.frame_id += 1
                if p["message"]:
                    job.add_log(f"[{p['stage']}] {p['message']}")

            # triangle list is needed before the first live frame
            if job.faces is None:
                job.faces = _soma_faces()
            (job.dir / "fit" / "dist.npy").unlink(missing_ok=True)  # written again with the new result
            res = fit_scan.run_fit(job.scan_path, job.dir / "fit", height=height, quality=quality,
                                   smoothness=smoothness, symmetry=symmetry, face_detail=face_detail,
                                   remove_internal=remove_internal, detail_only=detail_only,
                                   on_progress=on_progress, should_stop=lambda: job.stop, save_previews=False,
                                   face_coeffs=face_coeffs, size=fit_size or fit_scan.FIT_SIZE)
            with job.lock:
                job.rest = res["rest"].tobytes()
                job.rest_id += 1
                job.face_used = face_coeffs is not None  # only once the saved fit really has (or lacks) it
                job.stats = res["stats"]
                job.scan_scale = res["scan_scale"]
                job.status = "fitted"
                job.files = _list_files(job)
            save_meta(job, stats=job.stats, face_used=job.face_used)
            ensure_rebind(job.dir, job.add_log)  # the fit wrote the A-pose rest at the default strength
        except fit_scan.FitStopped:
            job.status = "stopped"
            job.add_log("stopped by user")
        except Exception as e:  # noqa: BLE001
            job.status = "error"
            job.add_log("ERROR: " + repr(e))
            job.add_log(traceback.format_exc())
        finally:
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass


_FACES_CACHE = None


def _soma_faces():
    """{'mid': bytes, 'low': bytes} int32 triangle lists for live display."""
    global _FACES_CACHE
    if _FACES_CACHE is None:
        import numpy as np
        from soma.assets import get_assets_dir
        d = np.load(Path(get_assets_dir()) / "SOMA_neutral.npz")
        _FACES_CACHE = {"mid": d["triangles"].astype(np.int32).tobytes(),
                        "low": d["triangles_low"].astype(np.int32).tobytes()}
    return _FACES_CACHE


def warmup():
    """Load torch/warp and both SOMA layers once so the first fit starts immediately."""
    with GPU_LOCK:
        try:
            print("warming up SOMA layers...", flush=True)
            from fit_common import get_layer
            get_layer("low")
            get_layer("mid")
            _soma_faces()
            print("warm-up done", flush=True)
        except Exception as e:  # noqa: BLE001
            print("warm-up failed:", e, flush=True)


def run_logged(job, cmd, cwd):
    job.add_log("$ " + " ".join(Path(c).name if i == 0 else c for i, c in enumerate(cmd)))
    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace")
    for line in p.stdout:
        line = line.rstrip()
        if line and not line.startswith("Fra:") and "Warp" not in line and not re.match(r"[WI]\d{4} ", line):
            job.add_log("  " + line[:300])
    if p.wait() != 0:
        raise RuntimeError(f"{Path(cmd[0]).name} exited with {p.returncode}")


def bake_textures(job: Job, tex_res):
    """albedo / height / detail normals from the scan (+ the face pictures), and the eyeballs."""
    fit_dir = job.dir / "fit"
    face_json = fit_dir / "face.json"
    face = ["--face", str(face_json)] if job.face_used and face_json.exists() else []
    job.stage = "bake"
    with GPU_LOCK:
        run_logged(job, [PY, "-W", "ignore", str(SCRIPTS / "bake_texture.py"), "scan", str(fit_dir),
                         str(job.scan_path), "--res", str(tex_res)] + face, cwd=str(SCRIPTS))
    apply_skin_match(job)
    job.stage = "eyes"
    try:
        run_logged(job, [PY, "-W", "ignore", str(SCRIPTS / "eyes.py"), str(fit_dir)] + face, cwd=str(SCRIPTS))
    except Exception as e:  # noqa: BLE001 - go on without eyeballs rather than fail
        (fit_dir / "eyes.npz").unlink(missing_ok=True)
        job.add_log(f"[eyes] skipped: {e}")


def bake_worker(job: Job, tex_res, status_after):
    try:
        job.status = "baking"
        bake_textures(job, tex_res)
        job.files = _list_files(job)
        job.stage = "done"
        job.status = status_after
        job.add_log("texture bake finished")
    except Exception as e:  # noqa: BLE001
        job.status = "error"
        job.add_log("ERROR: " + repr(e))


def export_worker(job: Job, tex_res, name, formats):
    job.status = "exporting"
    try:
        fit_dir = job.dir / "fit"
        exp_dir = job.dir / "export"
        exp_dir.mkdir(exist_ok=True)
        for f in exp_dir.iterdir():  # only this export's files are listed afterwards
            if f.is_file() and f.suffix in {".fbx", ".glb", ".blend", ".blend1"}:
                f.unlink()
        bake_textures(job, tex_res)
        hair_args = []
        hair_npz = fit_dir / "hair_export.npz"
        hair_npz.unlink(missing_ok=True)
        h = load_meta(job.dir).get("hair")
        if h:
            import numpy as np
            import hair
            job.stage = "hair"
            if h["name"] not in hair.list_hairs():
                job.add_log(f"[hair] {h['name']} is no longer in data/hair: exported without hair")
            else:
                hair.export_npz(hair_npz, h["name"], fit_dir / "package.npz",
                                np.frombuffer(_soma_faces()["mid"], np.int32), size=h["size"], up=h["up"],
                                forward=h["forward"], collide=h["collide"])
                hair_args = ["--hair", str(hair_npz)]
                job.add_log(f"[hair] {h['name']}")
        ensure_rebind(job.dir, job.add_log)
        job.stage = "blender"
        blender = blender_path()
        if not blender_found(blender):
            raise RuntimeError(f"Blender not found at {blender} (use 'set Blender path' under Export)")
        run_logged(job, [blender, "-b", "--factory-startup", "-P", str(SCRIPTS / "blender_export.py"), "--",
                         str(fit_dir / "package.npz"), str(fit_dir / "albedo.png"),
                         str(exp_dir / f"{name}.fbx"), name, "--formats", ",".join(formats),
                         "--pose_amount", str(pose_amount(job.dir))]
                   + (["--detail", str(fit_dir / "detail_bake.npz")] if (fit_dir / "detail_bake.npz").exists() else [])
                   + hair_args,
                   cwd=str(exp_dir))
        job.files = _list_files(job)
        job.status = "done"
        job.stage = "done"
        job.add_log("export finished")
    except Exception as e:  # noqa: BLE001
        job.status = "error"
        job.add_log("ERROR: " + repr(e))


def _list_files(job):
    out = []
    for sub in ("export", "fit"):
        d = job.dir / sub
        if d.exists():
            for f in sorted(d.iterdir()):
                if f.suffix in {".fbx", ".glb", ".blend", ".png", ".obj"}:
                    out.append(f"{sub}/{f.name}")
    return out


# ------------------------------------------------------------------ HTTP

# ---------------------------------------------------------------- demo clip preview on the fitted rest mesh
_ANIM_CACHE = {}


def anim_names():
    from anim_bvh import ANIM_DIR, CLIPS
    found = sorted(p.stem for p in ANIM_DIR.glob("*.bvh")) if ANIM_DIR.exists() else []
    return [c for c in CLIPS if c in found] + [c for c in found if c not in CLIPS]


def _cached(key, path, make):
    stamp = path.stat().st_mtime_ns  # a refit / refine rewrites the package
    hit = _ANIM_CACHE.get(key)
    if hit is None or hit[0] != stamp:
        hit = _ANIM_CACHE[key] = (stamp, make())
    return hit[1]


def skin_data(pkg_path):
    """mid rest verts f32 (V,3) + top-4 weights f32 (V,4) + joint ids u16 (V,4), concatenated."""
    import numpy as np

    def make():
        pkg = np.load(pkg_path)
        W = pkg["mid_weights"]
        idx = np.argsort(-W, axis=1)[:, :4]
        w = np.take_along_axis(W, idx, 1)
        w /= w.sum(1, keepdims=True) + 1e-12
        v = pkg["mid_verts"]
        body = (v.astype("<f4").tobytes() + w.astype("<f4").tobytes() + idx.astype("<u2").tobytes())
        return body, len(v)
    return _cached(("skin", str(pkg_path)), pkg_path, make)


def anim_data(pkg_path, clip):
    """Per-frame skinning matrices (F,J,3,4) f32 row-major: joint world @ inverse bind."""
    import numpy as np
    from anim_bvh import ANIM_DIR, IN_PLACE, LOOPS, clip_world

    def make():
        pkg = np.load(pkg_path)
        names = [str(n) for n in pkg["joint_names"]]
        bw = pkg["bind_world"].astype(np.float64)
        W, fps = clip_world(ANIM_DIR / f"{clip}.bvh", bw, names, in_place=(clip in IN_PLACE), loop=(clip in LOOPS))
        S = W @ np.linalg.inv(bw)[None]
        return S[:, :, :3, :].astype("<f4").tobytes(), fps, len(names)
    return _cached(("anim", str(pkg_path), clip), pkg_path, make)


def pose_amount(job_dir: Path) -> float:
    """Saved strength of the display A-pose correction (scripts/display_pose.py), 0..1."""
    from display_pose import DEFAULT_AMOUNT
    try:
        return min(max(float(load_meta(job_dir).get("display_pose", DEFAULT_AMOUNT)), 0.0), 1.0)
    except (TypeError, ValueError):
        return DEFAULT_AMOUNT


def ensure_scan_world(fit_dir: Path):
    """The scan pose's joints (needed for the back / neck part of the display pose); fits made before they were
    saved get them computed once, on the GPU unless a fit holds it (then the arms-only pose is used for now)."""
    from display_pose import SCAN_WORLD_FILE
    if (fit_dir / SCAN_WORLD_FILE).exists() or not (fit_dir / "params.npz").exists():
        return
    if GPU_LOCK.acquire(blocking=False):
        try:
            from fit_common import ensure_scan_world as ensure
            ensure(fit_dir)
        finally:
            GPU_LOCK.release()


REBIND_LOCK = threading.Lock()


def ensure_rebind(job_dir: Path, log=None):
    """The package's apose_* keys (the display A-pose as rest pose, display_pose.write_rebind) at the saved
    strength, for other apps reading package.npz. Cheap when already current."""
    import display_pose as dp
    pkg = job_dir / "fit" / "package.npz"
    if not pkg.exists():
        return
    ensure_scan_world(pkg.parent)
    try:
        with REBIND_LOCK:  # one writer at a time (slider saves run in threads)
            wrote = dp.write_rebind(pkg, pose_amount(job_dir))
        if wrote and log:
            log(f"[pose] package rest pose: display A-pose at {pose_amount(job_dir):.2f}")
    except Exception as e:  # noqa: BLE001 - derived data: never fail the caller over it
        print("rebind failed:", repr(e), flush=True)
        if log:
            log("[pose] could not write the A-pose rest into package.npz: " + repr(e))


def pose_data(pkg_path, amount):
    """Skinning matrices (1,J,3,4) f32 of the display A-pose at `amount`, in the /anim format."""
    import numpy as np
    import display_pose as dp
    ensure_scan_world(pkg_path.parent)
    sw = pkg_path.parent / dp.SCAN_WORLD_FILE
    key = ("pose", str(pkg_path), sw.exists())  # recomputed once the scan pose shows up
    bw, parents, names, corr = _cached(key, pkg_path, lambda: dp.load_for_package(pkg_path))
    S = dp.pose_world(bw, parents, names, corr, amount) @ np.linalg.inv(bw)
    return S[None, :, :3, :].astype("<f4").tobytes(), len(names)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # quiet polling
        if "/api/jobs/" in self.path and self.command == "GET":
            return
        super().log_message(fmt, *args)

    def _send(self, code, body=b"", ctype="application/json", headers=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json_body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    def _job(self, jid):
        job = JOBS_BY_ID.get(jid)
        if job is None:
            self._send(404, {"error": "unknown job"})
        return job

    def do_GET(self):
        u = urlparse(self.path)
        p = u.path
        if p in ("/", "/index.html"):
            return self._send(200, (WEB / "index.html").read_bytes(), "text/html; charset=utf-8")
        if p.startswith("/static/"):
            f = (WEB / p[len("/static/"):]).resolve()
            if WEB in f.parents and f.exists():
                # the Windows registry can map .js to text/plain, which browsers refuse for modules
                ctype = "text/javascript" if f.suffix == ".js" else mimetypes.guess_type(f.name)[0]
                return self._send(200, f.read_bytes(), ctype or "application/octet-stream")
            return self._send(404, {"error": "not found"})
        if p == "/api/anims":
            return self._send(200, {"clips": anim_names()})
        if p == "/api/hairs":
            import hair
            return self._send(200, {"hairs": [{"name": n, "chains": e["chains"] is not None}
                                              for n, e in hair.list_hairs().items()]})
        if p == "/api/projects":
            return self._send(200, {"projects": list_projects()})
        if p == "/api/blender":
            return self._send(200, {"path": blender_path(), "found": blender_found()})
        if p == "/api/face-presets":
            presets = face_presets()
            return self._send(200, {"presets": presets, "folders": [
                dict(path=f, default=i == 0, exists=Path(f).is_dir(), count=sum(p["folder"] == i for p in presets))
                for i, f in enumerate(face_folders())]})
        if p == "/api/face-presets/img":
            q = parse_qs(u.query)
            try:
                folder, file = int(q.get("folder", ["-1"])[0]), q.get("file", [""])[0]
            except ValueError:
                return self._send(400, {"error": "bad folder"})
            if not any(p["folder"] == folder and file in (p["front"], p["profile"]) for p in face_presets()):
                return self._send(404, {"error": "not found"})
            f = Path(face_folders()[folder]) / file
            return self._send(200, f.read_bytes(), mimetypes.guess_type(f.name)[0] or "application/octet-stream")
        m = re.fullmatch(r"/api/jobs/([\w-]+)(?:/(\w+))?(?:/(.+))?", p)
        if not m:
            return self._send(404, {"error": "not found"})
        job = self._job(m.group(1))
        if job is None:
            return
        what = m.group(2)
        if what is None:
            return self._send(200, job.to_json())
        if what == "frame":
            with job.lock:
                fr, fid = job.frame, job.frame_id
            if fr is None:
                return self._send(204)
            return self._send(200, fr, "application/octet-stream", {"X-Frame-Id": str(fid), "X-Lod": job.frame_lod,
                                                                    "Access-Control-Expose-Headers": "X-Frame-Id, X-Lod"})
        if what == "faces":
            if job.faces is None:
                return self._send(204)
            lod = parse_qs(u.query).get("lod", ["mid"])[0]
            return self._send(200, job.faces.get(lod, job.faces["mid"]), "application/octet-stream")
        if what == "rest":
            if job.rest is None:
                return self._send(204)
            return self._send(200, job.rest, "application/octet-stream")
        if what == "dist":
            f = job.dir / "fit" / "dist.npy"
            if job.status in BUSY or not f.exists():  # mid-fit it would belong to the previous result
                return self._send(204)
            import numpy as np
            return self._send(200, np.load(f).astype("<f4").tobytes(), "application/octet-stream")
        if what in ("skin", "anim"):
            pkg_path = job.dir / "fit" / "package.npz"
            if not pkg_path.exists():
                return self._send(204)
            if what == "skin":
                body, v = skin_data(pkg_path)
                return self._send(200, body, "application/octet-stream",
                                  {"X-Verts": str(v), "Access-Control-Expose-Headers": "X-Verts"})
            clip = m.group(3) or ""
            if clip not in anim_names():
                return self._send(404, {"error": "unknown clip"})
            body, fps, nj = anim_data(pkg_path, clip)
            return self._send(200, body, "application/octet-stream",
                              {"X-Fps": str(fps), "X-Joints": str(nj), "Access-Control-Expose-Headers": "X-Fps, X-Joints"})
        if what == "pose":  # display A-pose, one frame in the /anim format; ?amount= (default: the saved one)
            pkg_path = job.dir / "fit" / "package.npz"
            if not pkg_path.exists() or job.status == "fitting":
                return self._send(204)
            try:
                amount = min(max(float(parse_qs(u.query)["amount"][0]), 0.0), 1.0)
            except (KeyError, ValueError):
                amount = pose_amount(job.dir)
            body, nj = pose_data(pkg_path, amount)
            return self._send(200, body, "application/octet-stream",
                              {"X-Fps": "1", "X-Joints": str(nj), "Access-Control-Expose-Headers": "X-Fps, X-Joints"})
        if what == "textured":
            pkg_path = job.dir / "fit" / "package.npz"
            if not pkg_path.exists():
                return self._send(204)
            import preview
            return self._send(200, preview.textured_mesh(pkg_path), "application/octet-stream")
        if what == "hair":
            return self._get_hair(job, unquote(m.group(3) or ""), parse_qs(u.query))
        if what == "skincolor":
            import skin_match
            if not skin_match.available(job.dir / "fit"):
                return self._send(409, {"error": "bake the texture with the face pictures first"})
            try:
                stats = skin_match.analyse(job.dir / "fit")
            except Exception as e:  # noqa: BLE001
                return self._send(500, {"error": str(e)})
            return self._send(200, {"stats": stats, "params": load_meta(job.dir).get("skin_match")})
        if what == "scan":
            return self._send(200, Path(job.scan_path).read_bytes(), "application/octet-stream")
        if what == "file" and m.group(3):
            rel = m.group(3)
            if rel not in _list_files(job):
                return self._send(404, {"error": "not found"})
            f = job.dir / rel
            dl = "dl" in parse_qs(u.query)
            hdr = {"Content-Disposition": f'attachment; filename="{f.name}"'} if dl else {}
            return self._send(200, f.read_bytes(), mimetypes.guess_type(f.name)[0] or "application/octet-stream", hdr)
        return self._send(404, {"error": "not found"})

    def _get_hair(self, job, name, query):
        import numpy as np
        import hair
        pkg_path = job.dir / "fit" / "package.npz"
        if not pkg_path.exists():
            return self._send(204)
        if name not in hair.list_hairs():
            return self._send(404, {"error": "unknown hair"})

        def num(key, default, limit):
            return min(max(float(query.get(key, [default])[0]), -limit), limit)
        try:
            body = hair.build(name, pkg_path, np.frombuffer(_soma_faces()["mid"], np.int32),
                              size=max(num("size", 1.0, 1.5), 0.6), up=num("up", 0.0, 0.1),
                              forward=num("forward", 0.0, 0.1), collide=query.get("collide", ["1"])[0] == "1")
        except Exception as e:  # noqa: BLE001 - a malformed download must show up in the page, not drop the socket
            traceback.print_exc()
            return self._send(500, {"error": f"{type(e).__name__}: {e}"})
        return self._send(200, body, "application/octet-stream")

    def _post_hair(self, jid):
        """Hair settings of the project ({"name": ""} or null: no hair), kept in job.json for reopening and export."""
        job = self._job(jid)
        if job is None:
            return
        hair = clean_hair(self._json_body())
        save_meta(job, hair=hair)
        return self._send(200, {"hair": hair})

    def _put_face(self, jid, query):
        job = self._job(jid)
        if job is None:
            return
        q = parse_qs(query)
        view = q.get("view", [""])[0]
        if view not in ("front", "profile"):
            return self._send(400, {"error": "view must be front or profile"})
        ext = Path(q.get("name", ["face.png"])[0]).suffix.lower()
        if ext not in ALLOWED_IMG:
            return self._send(400, {"error": f"unsupported image type {ext}; use {sorted(ALLOWED_IMG)}"})
        n = int(self.headers.get("Content-Length") or 0)
        if not 0 < n <= MAX_IMG_BYTES:
            return self._send(400, {"error": "empty or too large image"})
        if job.status in BUSY:
            return self._send(409, {"error": "busy"})
        store_face(job, view, self.rfile.read(n), ext)
        return self._send(200, job.to_json())

    def _post_face_preset(self, jid):
        job = self._job(jid)
        if job is None:
            return
        body = self._json_body()
        try:
            preset = find_preset(int(body.get("folder", -1)), str(body.get("name", "")))
        except (TypeError, ValueError):
            preset = None
        if preset is None:
            return self._send(404, {"error": "unknown preset"})
        if job.status in BUSY:
            return self._send(409, {"error": "busy"})
        folder = Path(face_folders()[preset["folder"]])
        for view in ("front", "profile"):
            f = folder / preset[view]
            store_face(job, view, f.read_bytes(), f.suffix.lower())
        job.add_log(f"face preset {preset['name']}")
        return self._send(200, job.to_json())

    def _post_skin_color(self, jid):
        """{"mode":"blend","t"} | {"mode":"custom","lab":[L,a,b]} | {"mode":null} (remove): rewrite albedo.png.
        Matches also take "tol" (mask tolerance, sigma) and "even" (0..1), see skin_match."""
        import skin_match
        job = self._job(jid)
        if job is None:
            return
        if job.status in BUSY:
            return self._send(409, {"error": "busy"})
        if not skin_match.available(job.dir / "fit"):
            return self._send(409, {"error": "bake the texture with the face pictures first"})
        body = self._json_body()
        try:
            if body.get("mode") == "custom":
                lab = [float(x) for x in body["lab"]]
                if len(lab) != 3:
                    raise ValueError("lab needs 3 values")
                params = {"mode": "custom", "lab": [min(max(lab[0], 0), 100)] + lab[1:]}
            elif body.get("mode") == "blend":
                params = {"mode": "blend", "t": min(max(float(body.get("t", 0.5)), 0.0), 1.0)}
            else:
                params = None
            if params:
                params["tol"] = round(skin_match.tolerance(body), 2)
                params["even"] = round(min(max(float(body.get("even", 0.0)), 0.0), 1.0), 2)
        except (KeyError, TypeError, ValueError) as e:
            return self._send(400, {"error": f"bad parameters: {e}"})
        try:
            tgt = skin_match.apply(job.dir / "fit", params)
        except Exception as e:  # noqa: BLE001
            return self._send(500, {"error": str(e)})
        save_meta(job, skin_match=params)
        job.add_log(f"[skin] matched to Lab {tgt}" if params else "[skin] matching removed")
        return self._send(200, job.to_json())

    def _post_face_folder(self):
        body = self._json_body()
        path = str(body.get("path", "")).strip().strip('"')
        folders = face_folders()
        if body.get("remove"):
            if path not in folders[1:]:
                return self._send(404, {"error": "not an added folder"})
            folders.remove(path)
        else:
            if not path or not Path(path).is_dir():
                return self._send(400, {"error": f"not a folder: {path}"})
            path = str(Path(path).resolve())
            if path not in folders:
                folders.append(path)
        save_face_folders(folders)
        return self._send(200, {"folders": folders})

    def do_PUT(self):
        u = urlparse(self.path)
        m = re.fullmatch(r"/api/jobs/([\w-]+)/face", u.path)
        if m:
            return self._put_face(m.group(1), u.query)
        if u.path != "/api/upload":
            return self._send(404, {"error": "not found"})
        name = parse_qs(u.query).get("name", ["scan.glb"])[0]
        ext = Path(name).suffix.lower()
        if ext not in ALLOWED_EXT:
            return self._send(400, {"error": f"unsupported file type {ext}; use {sorted(ALLOWED_EXT)}"})
        n = int(self.headers.get("Content-Length") or 0)
        jid = uuid.uuid4().hex[:8]
        d = JOBS / jid
        d.mkdir(parents=True)
        dst = d / f"scan{ext}"
        remaining = n
        with open(dst, "wb") as f:
            while remaining > 0:
                chunk = self.rfile.read(min(1 << 20, remaining))
                if not chunk:
                    break
                f.write(chunk)
                remaining -= len(chunk)
        JOBS_BY_ID[jid] = Job(jid, str(dst))
        JOBS_BY_ID[jid].add_log(f"uploaded {name} ({n/1e6:.1f} MB)")
        save_meta(JOBS_BY_ID[jid], scan_name=Path(name).name)
        return self._send(200, {"id": jid})

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/api/face-folders":
            return self._post_face_folder()
        if path == "/api/blender":
            p = str(self._json_body().get("path") or "").strip().strip('"')
            if p and Path(p).is_dir():  # the install folder: the exe inside it
                p = str(Path(p) / ("blender.exe" if os.name == "nt" else "blender"))
            if not blender_found(p):
                return self._send(400, {"error": f"no Blender at {p or '(empty)'}"})
            save_blender_path(p)
            return self._send(200, {"path": p, "found": True})
        m = re.fullmatch(r"/api/jobs/([\w-]+)/face-preset", path)
        if m:
            return self._post_face_preset(m.group(1))
        m = re.fullmatch(r"/api/jobs/([\w-]+)/skincolor", path)
        if m:
            return self._post_skin_color(m.group(1))
        m = re.fullmatch(r"/api/jobs/([\w-]+)/hair", path)
        if m:
            return self._post_hair(m.group(1))
        m = re.fullmatch(r"/api/jobs/([\w-]+)/pose", path)
        if m:
            job = self._job(m.group(1))
            if job is None:
                return
            try:
                amount = min(max(float(self._json_body().get("amount")), 0.0), 1.0)
            except (TypeError, ValueError):
                return self._send(400, {"error": "amount must be a number 0..1"})
            save_meta(job, display_pose=amount)
            if job.status not in BUSY:  # a running fit / export writes the package itself
                threading.Thread(target=ensure_rebind, args=(job.dir,), daemon=True).start()
            return self._send(200, {"display_pose": amount})
        m = re.fullmatch(r"/api/jobs/([\w-]+)/(fit|refine|face|stop|bake|export|open)", urlparse(self.path).path)
        if not m:
            return self._send(404, {"error": "not found"})
        if m.group(2) == "open":
            try:
                job = open_job(m.group(1))
            except FileNotFoundError:
                return self._send(404, {"error": "no such project"})
            return self._send(200, dict(job.to_json(), meta=load_meta(job.dir)))
        job = self._job(m.group(1))
        if job is None:
            return
        body = self._json_body()
        action = m.group(2)
        if action in ("fit", "refine", "face"):
            if job.status in BUSY:
                return self._send(409, {"error": "busy"})
            detail_only, face_only = action != "fit", action == "face"
            if detail_only and not (job.dir / "fit" / "coarse.npz").exists():
                return self._send(409, {"error": "run a full fit first"})
            if face_only:
                if len(job.face_paths) != 2:
                    return self._send(409, {"error": "add a front and a profile picture first"})
                # height and internal-face removal belong to the saved body fit, whatever the form says now
                saved = load_meta(job.dir).get("fit_params", {})
                body.update({k: saved[k] for k in ("height", "fit_size", "quality", "remove_internal") if k in saved},
                            use_face=True)
            else:
                job.rest = None  # a face-only run keeps the current mesh until it has a new one
                job.stats = None
            job.stop = False
            job.status = "queued"
            save_meta(job, fit_params=body)
            threading.Thread(target=fit_worker, daemon=True, args=(
                job, float(body.get("height", 1.70)), float(body.get("quality", 1.0)),
                float(body.get("smoothness", 0.3)), float(body.get("symmetry", 0.5)),
                float(body.get("face_detail", 0.95)), bool(body.get("remove_internal", True)),
                detail_only, bool(body.get("use_face", False)), face_only, float(body.get("fit_size") or 0))).start()
        elif action == "stop":
            job.stop = True
        elif action in ("bake", "export"):
            if job.status in BUSY or not (job.dir / "fit" / "package.npz").exists():
                return self._send(409, {"error": "busy" if job.status in BUSY else "run a fit first"})
            tex_res = int(body.get("tex_res", 2048))
            if action == "bake":
                after = "done" if job.status == "done" else "fitted"
                job.status = "queued"
                threading.Thread(target=bake_worker, daemon=True, args=(job, tex_res, after)).start()
            else:
                name = re.sub(r"[^\w-]", "_", body.get("name") or "Character")[:40] or "Character"
                formats = [f for f in EXPORT_FORMATS if f in (body.get("formats") or EXPORT_FORMATS)]
                if not formats:
                    return self._send(400, {"error": "tick at least one format"})
                if not blender_found():
                    return self._send(409, {"error": "blender not found", "blender": blender_path()})
                if "hair" in body:
                    save_meta(job, hair=clean_hair(body["hair"]))
                save_meta(job, export=dict(name=name, tex_res=tex_res, formats=formats))
                job.status = "queued"
                threading.Thread(target=export_worker, daemon=True, args=(job, tex_res, name, formats)).start()
        return self._send(200, job.to_json())


class ExclusiveServer(ThreadingHTTPServer):
    """Refuse to share the port (Windows SO_REUSEADDR lets several servers bind the same port)."""
    allow_reuse_address = False

    def server_bind(self):
        import socket
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def main():
    port = int(os.environ.get("PORT", 8765))
    url = f"http://127.0.0.1:{port}/"
    open_page = (lambda: webbrowser.open(url)) if "--open" in sys.argv[1:] else (lambda: None)
    try:
        srv = ExclusiveServer(("127.0.0.1", port), Handler)
    except OSError as e:
        print(f"[!] port {port} is already in use ({e}). Another instance of the app is probably running;"
              f" close it or set PORT to another value.", flush=True)
        open_page()  # show the running instance
        sys.exit(1)
    print(f"SOMA fit app on {url}  (Ctrl+C to quit)", flush=True)
    # the socket is already listening: a request made before serve_forever waits instead of being refused
    threading.Thread(target=open_page, daemon=True).start()
    threading.Thread(target=warmup, daemon=True).start()
    srv.serve_forever()


if __name__ == "__main__":
    main()
