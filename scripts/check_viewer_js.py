"""Syntax-check the viewer's module script (app/web/index.html) with `node --check`."""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

html = (Path(__file__).resolve().parent.parent / "app" / "web" / "index.html").read_text(encoding="utf-8")
js = re.search(r'<script type="module">(.*?)</script>', html, re.S).group(1)
with tempfile.TemporaryDirectory() as d:
    f = Path(d) / "viewer.mjs"
    f.write_text(js, encoding="utf-8")
    r = subprocess.run(["node", "--check", str(f)], capture_output=True, text=True)
print(r.stderr or "JS OK")
sys.exit(r.returncode)
