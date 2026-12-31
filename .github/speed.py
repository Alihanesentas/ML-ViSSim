"""Scratch: how fast six live screens are. Every picture of a playback, and what of it the page itself takes."""
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path
from urllib.parse import quote
from playwright.sync_api import sync_playwright
root = Path(__file__).parents[1]
server = subprocess.Popen([sys.executable, "app.py"], cwd=root / "backend", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
base = "http://127.0.0.1:5000/"
for _ in range(60):
    try: urllib.request.urlopen(base); break
    except OSError: time.sleep(0.5)
PLAN = json.load(open(root / ".github" / "friedman.json"))
SIX = [["features", 4, 1], ["training", 2, 1], ["data", 2, 1, {"colour": "off"}], ["predictions", 2, 1], ["groups", 2, 1]]
INIT = "Storage.prototype.getItem = new Proxy(Storage.prototype.getItem, {apply: (t, s, a) => /tour|seen/i.test(a[0]) ? '1' : /folded/.test(a[0]) ? '1' : Reflect.apply(t, s, a)});"
COUNT = """async (ms) => { const times = [], work = []; const put = desk.put.bind(desk); desk.put = (x) => { const t = performance.now(); put(x); work.push(performance.now() - t); };
  document.querySelector('#play').click(); let last = performance.now(); const end = last + ms;
  await new Promise((done) => { const next = (now) => { times.push(now - last); last = now; now < end ? requestAnimationFrame(next) : done(); }; requestAnimationFrame(next); });
  desk.put = put; const s = (l, p) => { l = [...l].sort((a, b) => a - b); return +l[Math.floor(p * (l.length - 1))].toFixed(1); };
  return { pictures: times.length, middle: s(times, .5), slowest20: s(times, .95), work: s(work, .5), work20: s(work, .95) }; }"""
with sync_playwright() as p:
    args = ["--use-angle=metal", "--enable-gpu"] if sys.platform == "darwin" else ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
    b = p.chromium.launch(channel="chrome" if sys.platform == "darwin" else None, headless=sys.platform != "darwin", args=args)
    for name, screens, size, slow in [("one", SIX[:1], (1440, 900), 1), ("3D alone", SIX[1:2], (1440, 900), 1), ("five", SIX, (1440, 900), 1), ("five 1920", SIX, (1920, 1080), 1), ("five, 4x slower", SIX, (1440, 900), 4), ("five + maze", [*SIX, ["maze", 2, 1]], (1440, 900), 1), ("phone 4x slower", SIX, (390, 844), 4), ("two 3D + two maps", [SIX[1], SIX[1], SIX[2], SIX[4], SIX[0], SIX[3]], (1440, 900), 1)]:
        page = b.new_page(viewport={"width": size[0], "height": size[1]}, device_scale_factor=2); page.on("pageerror", lambda e: print("ERROR", name, e)); page.add_init_script(INIT)
        page.goto(base + "playground.html#" + quote(json.dumps(PLAN | {"screens": [[*one, {}][:4] if len(one) < 4 else one for one in screens]}))); page.wait_for_timeout(2500); page.wait_for_function("!document.body.hasAttribute('aria-busy')", timeout=60000); page.wait_for_timeout(2500)
        if name == "one": print("NOTE gpu", page.evaluate("(() => { const g = document.createElement('canvas').getContext('webgl2'); const e = g.getExtension('WEBGL_debug_renderer_info'); return e ? g.getParameter(e.UNMASKED_RENDERER_WEBGL) : '?'; })()"), page.evaluate("navigator.hardwareConcurrency"))
        if slow > 1: page.context.new_cdp_session(page).send("Emulation.setCPUThrottlingRate", {"rate": slow})
        print("ROW", name, json.dumps(page.evaluate(COUNT, 6000)), "heap MB", round(page.evaluate("performance.memory.usedJSHeapSize") / 1e6))
        page.close()
    b.close()
server.terminate()
