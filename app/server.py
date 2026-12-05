"""SOMA scan-fit web app. Stdlib HTTP server; GPU work runs in background threads.

Routes
  GET  /                         -> web UI
  PUT  /api/upload?name=x.glb    -> raw file body, returns {"id"}
  PUT  /api/jobs/<id>/face?view=front|profile&name=x.png -> raw image body for the frommhr face reader
  POST /api/jobs/<id>/fit        -> {"height","quality","smoothness",...,"use_face"}
  POST /api/jobs/<id>/stop
  POST /api/jobs/<id>/export     -> {"tex_res","name"}
  GET  /api/jobs/<id>            -> status json
  GET  /api/jobs/<id>/frame      -> latest fit vertices (float32 LE, Vx3); header X-Frame-Id
  GET  /api/jobs/<id>/faces      -> int32 triangles (Fx3)
  GET  /api/jobs/<id>/rest       -> float32 rest-pose vertices
  GET  /api/jobs/<id>/file/<n>   -> download a result file
"""
import json
import mimetypes
import os
import re
import subprocess
import sys
import threading
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
WEB = Path(__file__).resolve().parent / "web"
JOBS = ROOT / "jobs"
JOBS.mkdir(exist_ok=True)
sys.path.insert(0, str(SCRIPTS))
os.chdir(SCRIPTS)  # fit modules use relative imports of each other

BLENDER = os.environ.get("BLENDER", r"D:\Program Files\Blender Foundation\Blender 5.2\blender.exe")
PY = sys.executable
GPU_LOCK = threading.Lock()
ALLOWED_EXT = {".glb", ".obj", ".ply", ".stl"}
ALLOWED_IMG = {".png", ".jpg", ".jpeg", ".webp"}
MAX_IMG_BYTES = 50 << 20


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
                        can_refine=(self.dir / "fit" / "coarse.npz").exists(),
                        scan_scale=self.scan_scale, stats=self.stats, files=self.files,
                        scan_name=Path(self.scan_path).name, face_views=sorted(self.face_paths))


JOBS_BY_ID: dict[str, Job] = {}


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
    out.unlink(missing_ok=True)
    job.stage = "face"
    run_logged(job, [PY, "-W", "ignore", str(SCRIPTS / "face_reader.py"), front, profile, str(out),
                     "--work", str(fit_dir)], cwd=str(SCRIPTS))
    return json.loads(out.read_text())["mhr_head"]


def fit_worker(job: Job, height, quality, smoothness, symmetry, face_detail, remove_internal, detail_only=False,
               use_face=False):
    job.status = "queued"
    job.add_log("waiting for GPU..." + (" (detail-only refine)" if detail_only else ""))
    with GPU_LOCK:
        job.status = "fitting"
        try:
            import fit_scan  # imported lazily (torch/warp startup)

            face_coeffs = None
            if use_face and len(job.face_paths) == 2:
                try:
                    face_coeffs = read_face(job)
                except Exception as e:  # noqa: BLE001 - the body fit goes on without the face
                    job.add_log(f"[face] reading failed, fitting without it: {e}")
            job.face_used = face_coeffs is not None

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
            res = fit_scan.run_fit(job.scan_path, job.dir / "fit", height=height, quality=quality,
                                   smoothness=smoothness, symmetry=symmetry, face_detail=face_detail,
                                   remove_internal=remove_internal, detail_only=detail_only,
                                   on_progress=on_progress, should_stop=lambda: job.stop, save_previews=False,
                                   face_coeffs=face_coeffs)
            with job.lock:
                job.rest = res["rest"].tobytes()
                job.stats = res["stats"]
                job.scan_scale = res["scan_scale"]
                job.status = "fitted"
                job.files = _list_files(job)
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


def export_worker(job: Job, tex_res, name):
    job.status = "exporting"
    try:
        fit_dir = job.dir / "fit"
        exp_dir = job.dir / "export"
        exp_dir.mkdir(exist_ok=True)
        job.stage = "bake"
        run_logged(job, [PY, "-W", "ignore", str(SCRIPTS / "bake_texture.py"), "scan", str(fit_dir),
                         str(job.scan_path), "--res", str(tex_res)]
                   + (["--face", str(fit_dir / "face.json")] if job.face_used and (fit_dir / "face.json").exists() else []),
                   cwd=str(SCRIPTS))
        job.stage = "eyes"
        face_json = fit_dir / "face.json"
        try:
            run_logged(job, [PY, "-W", "ignore", str(SCRIPTS / "eyes.py"), str(fit_dir)]
                       + (["--face", str(face_json)] if job.face_used and face_json.exists() else []), cwd=str(SCRIPTS))
        except Exception as e:  # noqa: BLE001 - export without eyeballs rather than fail
            (fit_dir / "eyes.npz").unlink(missing_ok=True)
            job.add_log(f"[eyes] skipped: {e}")
        job.stage = "blender"
        if not Path(BLENDER).exists():
            raise RuntimeError(f"Blender not found at {BLENDER} (set BLENDER env var)")
        run_logged(job, [BLENDER, "-b", "--factory-startup", "-P", str(SCRIPTS / "blender_export.py"), "--",
                         str(fit_dir / "package.npz"), str(fit_dir / "albedo.png"),
                         str(exp_dir / f"{name}.fbx"), name]
                   + (["--detail", str(fit_dir / "detail_bake.npz")] if (fit_dir / "detail_bake.npz").exists() else []),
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
                return self._send(200, f.read_bytes(), mimetypes.guess_type(f.name)[0] or "application/octet-stream")
            return self._send(404, {"error": "not found"})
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
        if job.status in ("queued", "fitting", "exporting"):
            return self._send(409, {"error": "busy"})
        data = self.rfile.read(n)
        for old in job.dir.glob(f"face_{view}.*"):
            old.unlink()
        dst = job.dir / f"face_{view}{ext}"
        dst.write_bytes(data)
        job.face_paths[view] = str(dst)
        job.add_log(f"face {view} picture {len(data)/1e6:.1f} MB")
        return self._send(200, job.to_json())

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
        return self._send(200, {"id": jid})

    def do_POST(self):
        m = re.fullmatch(r"/api/jobs/([\w-]+)/(fit|refine|stop|export)", urlparse(self.path).path)
        if not m:
            return self._send(404, {"error": "not found"})
        job = self._job(m.group(1))
        if job is None:
            return
        body = self._json_body()
        action = m.group(2)
        if action in ("fit", "refine"):
            if job.status in ("queued", "fitting", "exporting"):
                return self._send(409, {"error": "busy"})
            detail_only = action == "refine"
            if detail_only and not (job.dir / "fit" / "coarse.npz").exists():
                return self._send(409, {"error": "run a full fit first"})
            job.stop = False
            job.rest = None
            job.stats = None
            threading.Thread(target=fit_worker, daemon=True, args=(
                job, float(body.get("height", 1.70)), float(body.get("quality", 1.0)),
                float(body.get("smoothness", 1.0)), float(body.get("symmetry", 0.5)),
                float(body.get("face_detail", 0.3)), bool(body.get("remove_internal", True)),
                detail_only, bool(body.get("use_face", False)))).start()
        elif action == "stop":
            job.stop = True
        elif action == "export":
            if job.status not in ("fitted", "done", "error") or not (job.dir / "fit" / "package.npz").exists():
                return self._send(409, {"error": "run a fit first"})
            name = re.sub(r"[^\w-]", "_", body.get("name") or "Character")[:40] or "Character"
            threading.Thread(target=export_worker, daemon=True,
                             args=(job, int(body.get("tex_res", 2048)), name)).start()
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
    try:
        srv = ExclusiveServer(("127.0.0.1", port), Handler)
    except OSError as e:
        print(f"[!] port {port} is already in use ({e}). Another instance of the app is probably running;"
              f" close it or set PORT to another value.", flush=True)
        sys.exit(1)
    print(f"SOMA fit app on http://127.0.0.1:{port}  (Ctrl+C to quit)", flush=True)
    threading.Thread(target=warmup, daemon=True).start()
    srv.serve_forever()


if __name__ == "__main__":
    main()
