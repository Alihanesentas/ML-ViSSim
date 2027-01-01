"""Scratch: the slides of the introduction in pictures, and how smoothly they run."""
import base64, io, os, subprocess, sys, time
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright
root = Path(__file__).parents[1]; what = os.environ["PART"]
def put(name, raw):
    text = base64.b64encode(raw).decode()
    for k in range(0, len(text), 20000): print("PART", name, text[k:k + 20000])
here = root / "frontend"
subprocess.Popen([sys.executable, "-m", "http.server", "5000", "--bind", "127.0.0.1"], cwd=here, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); time.sleep(1)
def swipe(page, far, ms=12, hold=False, steps=12):
    w, h = page.viewport_size["width"], page.viewport_size["height"]; c = page.context.new_cdp_session(page); y, x = h * .45, w * (.85 if far > 0 else .15)
    f = lambda kind, *xs: c.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": [{"x": q, "y": y} for q in xs]})
    f("touchStart", x)
    for k in range(1, steps + 1): f("touchMove", x - far * k / steps); page.wait_for_timeout(ms)
    if hold: return lambda: f("touchEnd")
    f("touchEnd"); c.detach()
def keep(name, page, q=82):
    im = Image.open(io.BytesIO(page.screenshot())).convert("RGB"); out = io.BytesIO(); im.save(out, "WEBP", quality=q); put(name + ".webp", out.getvalue())
LOOK = """() => { const s = document.querySelectorAll('.slide')[document.body.dataset.part - 1], w = s.querySelector('.words'), p = s.querySelector('.picture');
 return `part ${document.body.dataset.part} words ${w.scrollHeight}/${w.clientHeight} top ${Math.round(w.getBoundingClientRect().top)} picture ${p.clientWidth}x${p.clientHeight} wide ${document.documentElement.scrollWidth} told "${document.getElementById('told').textContent}"`; }"""
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
    def open_(w, h, light=False, motion="reduce", touch=False, sharp=1, url="http://127.0.0.1:5000/intro.html", **more):
        c = b.new_context(viewport={"width": w, "height": h}, is_mobile=touch, has_touch=touch, device_scale_factor=sharp, reduced_motion=motion, **more); g = c.new_page()
        g.on("pageerror", lambda e: print("CHECK ERROR", what, e)); g.on("console", lambda m: print("CHECK CONSOLE", m.text[:300]) if m.type == "error" else None)
        if light: g.add_init_script("localStorage.setItem('theme','light')")
        g.goto(url); g.wait_for_selector("body[data-ready]", timeout=30000); g.wait_for_timeout(900); return g
    def done(name, g):
        g.context.close(); subprocess.run("ffmpeg -loglevel error -i $(ls -t /tmp/v/*.webm | head -1) -c:v libx264 -crf 23 -pix_fmt yuv420p -movflags +faststart -y /tmp/v.mp4", shell=True, check=True); put(name, Path("/tmp/v.mp4").read_bytes())
    N = 10
    if what == "film-desk":
        g = open_(1280, 760, motion="no-preference", record_video_dir="/tmp/v", record_video_size={"width": 1280, "height": 760})
        for k in range(1, N):
            g.wait_for_timeout([0, 7000, 5000, 6500, 6500, 8000, 6500, 5500, 7500, 6500][k])
            g.keyboard.press("ArrowRight"); g.wait_for_timeout(500)
        g.wait_for_timeout(3000); done("desk.mp4", g)
    elif what == "film-phone":
        g = open_(412, 780, motion="no-preference", touch=True, sharp=2, record_video_dir="/tmp/v", record_video_size={"width": 412, "height": 780})
        for k in range(1, N):
            g.wait_for_timeout([0, 7000, 5000, 6500, 6500, 8000, 6500, 5500, 7500, 6500][k])
            swipe(g, 250, 14); g.wait_for_timeout(500)
        g.wait_for_timeout(3500); done("phone.mp4", g)
    elif what == "map":
        for light in (False, True):
            g = open_(412, 780, light, touch=True, sharp=2); g.context.add_init_script("const q = HTMLCanvasElement.prototype.getContext; HTMLCanvasElement.prototype.getContext = function (k, ...r) { return k.startsWith('webgl') ? null : q.call(this, k, ...r); };")
            g.reload(); g.wait_for_timeout(1500); keep(f"map-{int(light)}", g)
    elif what == "probe":
        for (w, h) in ((412, 780), (820, 1100), (844, 390), (700, 1000)):
            g = open_(w, h, touch=True); c = g.context.new_cdp_session(g)
            print("CHECK at", w, g.evaluate("([x, y]) => { const e = document.elementFromPoint(x, y); return e.tagName + '.' + e.className + '#' + e.id + ' ' + getComputedStyle(e).touchAction + ' deck ' + getComputedStyle(deck).overflow + ' ' + deck.scrollWidth + '/' + deck.clientWidth + ' ' + getComputedStyle(document.body).touchAction; }", [w * .85, h * .45]))
            g.evaluate("() => { window.log = []; for (const n of ['touchstart', 'touchmove', 'touchend', 'touchcancel', 'pointercancel']) addEventListener(n, () => log.push(n[5] + Math.round(deck.scrollLeft)), { passive: true, capture: true }); deck.addEventListener('scroll', () => log.push('S' + Math.round(deck.scrollLeft))); deck.addEventListener('scrollend', () => log.push('E' + Math.round(deck.scrollLeft))); }")
            for yy in (.45, .8):
                f = lambda kind, *xs: c.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": [{"x": q, "y": h * yy} for q in xs]})
                f("touchStart", w * .85)
                for k in range(1, 13): f("touchMove", w * .85 - w * .62 * k / 12); g.wait_for_timeout(16)
                f("touchEnd"); g.wait_for_timeout(900); print("CHECK", w, yy, g.evaluate("log.splice(0).join(' ')"))
    elif what.startswith("shape-"):
        sys.path.insert(0, str(root / "backend")); os.chdir(root / "backend"); import json
        from tests.unit import record_slides as r
        r.HEART = {"shape": what[6:]}; d = r.noise(); print("CHECK", what, d["trained"]); put(what + ".json", json.dumps(d).encode())
    elif what == "why":
        g = open_(412, 780, motion="no-preference", touch=True, sharp=2.6); c = g.context.new_cdp_session(g); c.send("Emulation.setCPUThrottlingRate", {"rate": 4}); c.send("Profiler.enable")
        for k in range(1, 5): swipe(g, 250); g.wait_for_timeout(900)
        for k in range(5, 8):
            c.send("Profiler.start"); g.wait_for_timeout(4000); r = c.send("Profiler.stop")["profile"]; names = {n["id"]: n for n in r["nodes"]}; took = {}
            for i, d in zip(r["samples"], r["timeDeltas"]):
                f = names[i]["callFrame"]; key = f["functionName"] + " " + f["url"].split("/")[-1] + ":" + str(f["lineNumber"]); took[key] = took.get(key, 0) + d / 1000
            print("CHECK why", k, [(a, round(b)) for a, b in sorted(took.items(), key=lambda x: -x[1])[:9]], "worst", max(r["timeDeltas"]) / 1000)
            swipe(g, 250); g.wait_for_timeout(500)
    elif what == "pace":
        g = open_(412, 780, motion="no-preference", touch=True, sharp=2.6); c = g.context.new_cdp_session(g); c.send("Emulation.setCPUThrottlingRate", {"rate": 4})
        START = "() => { window.gaps = []; let last = performance.now(); window.on = true; const t = (ms) => { gaps.push(ms - last); last = ms; if (on) requestAnimationFrame(t); }; requestAnimationFrame(t); }"
        STOP = "() => { on = false; const s = gaps.slice(1).sort((a, b) => a - b); return `frames ${s.length} middle ${s[s.length >> 1].toFixed(1)} ms, slowest tenth ${s[Math.floor(s.length * .9)].toFixed(1)} ms, worst ${s.at(-1).toFixed(0)} ms`; }"
        for k in range(1, N + 1):
            g.wait_for_timeout(600); g.evaluate(START); g.wait_for_timeout(3000); print("CHECK plays", k, g.evaluate(STOP))
            g.evaluate(START); 
            if k < N: swipe(g, 250)
            g.wait_for_timeout(700); print("CHECK swipe", k, g.evaluate(STOP), g.evaluate("document.body.dataset.part"))
    else:
        w, h, light, touch, sharp = {"desk": (1440, 900, False, False, 1), "light": (1440, 900, True, False, 1), "tablet": (820, 1100, False, True, 1), "phone": (412, 780, False, True, 2), "small": (360, 640, True, True, 2), "side": (844, 390, False, True, 1), "phone-light": (390, 844, True, True, 2)}[what]
        g = open_(w, h, light, touch=touch, sharp=sharp)
        for k in range(1, N + 1):
            g.wait_for_timeout(500); print("CHECK", what, g.evaluate(LOOK)); keep(f"{what}-{k:02d}", g)
            if what == "desk" and k == 4:
                for v in ("mixture", "density"): g.locator(f"input[value={v}] + span").click(); g.wait_for_timeout(300); keep(f"desk-04-{v}", g)
            if k < N: swipe(g, w * .62) if touch else g.keyboard.press("ArrowRight"); g.wait_for_timeout(700)
        if what in ("phone", "desk"):
            g.context.close(); g = open_(w, h, light, touch=touch, sharp=sharp, motion="no-preference")
            g.wait_for_timeout(2500); keep(f"{what}-m1", g)
            for k in range(4):
                if touch: swipe(g, 260); g.wait_for_timeout(3200); keep(f"{what}-m{k + 2}", g)
                else: g.keyboard.press("ArrowRight"); g.wait_for_timeout(3200); keep(f"{what}-m{k + 2}", g)
            if touch: end = swipe(g, 190, hold=True); g.wait_for_timeout(100); keep(f"{what}-mid", g); end()
    b.close()
