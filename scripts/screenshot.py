"""Screenshot the web app (for checking UI changes without a human in the loop).

Drives the installed Microsoft Edge through Playwright (no browser download), so the 3D view renders with
the real GPU. The app server must be running (run_app.bat, port 8765).

    .venv/Scripts/python scripts/screenshot.py                         # empty page -> out/shot.png
    .venv/Scripts/python scripts/screenshot.py --project b50faec8      # reopen a job, wait, shoot
    .venv/Scripts/python scripts/screenshot.py --project b50faec8 click:#vp-shading wait:0.5 --view
    .venv/Scripts/python scripts/screenshot.py "eval:document.title" hover:#vp-overlays

Steps run in order after the page (and project) is loaded:
    click:<css>   hover:<css>   wait:<seconds>   eval:<js expression, result printed>   key:<key name>
    select:<css>=<value>   (set a <select> and fire change)
--view crops to the 3D view, --clip x,y,w,h to a page region. Browser console errors are printed.
"""
import argparse
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent

ap = argparse.ArgumentParser()
ap.add_argument("steps", nargs="*")
ap.add_argument("--url", default="http://127.0.0.1:8765/")
ap.add_argument("--project", help="job id to reopen (jobs/<id>)")
ap.add_argument("--settle", type=float, default=3.0, help="seconds to wait after opening a project")
ap.add_argument("--out", default=str(ROOT / "out" / "shot.png"))
ap.add_argument("--size", default="1600x900")
ap.add_argument("--view", action="store_true", help="crop to the 3D view")
ap.add_argument("--clip", help="x,y,w,h page region")
ap.add_argument("--headed", action="store_true")
a = ap.parse_args()

w, h = map(int, a.size.lower().split("x"))
errors = []
with sync_playwright() as p:
    browser = p.chromium.launch(channel="msedge", headless=not a.headed,
                                args=["--use-angle=d3d11", "--enable-gpu", "--ignore-gpu-blocklist"])
    page = browser.new_page(viewport={"width": w, "height": h})
    page.on("console", lambda m: m.type == "error" and errors.append(m.text))
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(a.url, wait_until="networkidle")
    if a.project:
        page.click("#projects")  # focus reloads the list
        page.wait_for_function(f"!!document.querySelector('#projects option[value=\"{a.project}\"]')", timeout=10000)
        page.select_option("#projects", a.project)
        page.click("#openbtn")
        page.wait_for_function("document.querySelector('#status').textContent !== 'Opening project…'", timeout=15000)
        time.sleep(a.settle)
    for s in a.steps:
        kind, _, arg = s.partition(":")
        if kind == "click":
            page.click(arg)
        elif kind == "hover":
            page.hover(arg)
        elif kind == "wait":
            time.sleep(float(arg))
        elif kind == "key":
            page.keyboard.press(arg)
        elif kind == "select":
            sel, _, val = arg.partition("=")
            page.select_option(sel, val)
        elif kind == "eval":
            print("eval:", page.evaluate(arg))
        else:
            sys.exit(f"unknown step {s!r}")
        time.sleep(0.15)
    time.sleep(0.5)  # a few frames for the render loop
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.view:
        page.locator("#view").screenshot(path=str(out))
    elif a.clip:
        x, y, cw, ch = map(float, a.clip.split(","))
        page.screenshot(path=str(out), clip={"x": x, "y": y, "width": cw, "height": ch})
    else:
        page.screenshot(path=str(out))
    browser.close()
for e in errors:
    print("console error:", e)
print(out)
