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
    im = Image.open(io.BytesIO(page.screenshot(timeout=60000))).convert("RGB"); out = io.BytesIO(); im.save(out, "WEBP", quality=q); put(name + ".webp", out.getvalue())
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
    elif what == "pace-hands":
        import re as _re
        HANDLE = _re.search(r'HANDLE = """(.*?)"""', (root / "backend/tests/browser/test_intro_live.py").read_text(), _re.S)[1]
        g = open_(412, 780, motion="no-preference", touch=True, sharp=2.6); c = g.context.new_cdp_session(g)
        START = "() => { window.gaps = []; let last = performance.now(); window.on = true; const t = (ms) => { gaps.push(ms - last); last = ms; if (on) requestAnimationFrame(t); }; requestAnimationFrame(t); }"
        STOP = "() => { on = false; const s = gaps.slice(1).sort((a, b) => a - b); return `frames ${s.length} middle ${s[s.length >> 1].toFixed(1)} ms, slowest tenth ${s[Math.floor(s.length * .9)].toFixed(1)} ms, worst ${s.at(-1).toFixed(0)} ms`; }"
        f = lambda kind, *xs: c.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": [{"x": q, "y": w} for q, w in xs]})
        for k in (1, 3, 5, 8, 2, 7):
            c.send("Emulation.setCPUThrottlingRate", {"rate": 1}); g.evaluate("(k) => document.querySelectorAll('#marks button')[k].click()", k); g.wait_for_timeout(1500)
            if k == 3: g.locator("input[value=means] + span").click()
            g.wait_for_timeout(8500)
            if k in (2, 7):
                b_ = g.locator(".picture").nth(k).bounding_box(); c.send("Emulation.setCPUThrottlingRate", {"rate": 4}); g.touchscreen.tap(b_["x"] + 250, b_["y"] + 230); g.evaluate(START); g.wait_for_timeout(3500); print("CHECK after a tap", k, g.evaluate(STOP)); continue
            x, y = g.evaluate(HANDLE, k); c.send("Emulation.setCPUThrottlingRate", {"rate": 4}); f("touchStart", (x, y)); g.wait_for_timeout(300); g.evaluate(START)
            for n in range(60): f("touchMove", (x - n, y + 40 * ((n % 20) / 20))); g.wait_for_timeout(16)
            print("CHECK drag", k, g.evaluate(STOP)); f("touchEnd"); g.evaluate(START); g.wait_for_timeout(2500); print("CHECK after", k, g.evaluate(STOP))
    elif what.startswith("film-hands"):
        import re as _re
        HANDLE = _re.search(r'HANDLE = """(.*?)"""', (root / "backend/tests/browser/test_intro_live.py").read_text(), _re.S)[1]
        small = "phone" in what; size = (412, 780) if small else (1280, 760)
        g = open_(*size, motion="no-preference", touch=small, sharp=1, record_video_dir="/tmp/v", record_video_size={"width": size[0], "height": size[1]})
        # The film shows where the pointer is.
        g.evaluate("""() => { const d = document.createElement('div'); d.style.cssText = 'position:fixed;z-index:99;width:22px;height:22px;margin:-11px;border-radius:50%;border:2px solid #fff;background:rgb(255 255 255/.25);pointer-events:none;left:-50px;top:0;box-shadow:0 0 0 1px #0008'; document.body.append(d);
          const at = (e) => { if (!e.isTrusted) return; d.style.left = e.clientX + 'px'; d.style.top = e.clientY + 'px'; }; for (const n of ['pointermove', 'pointerdown']) addEventListener(n, at, true);
          addEventListener('pointerdown', () => { d.style.background = 'rgb(255 255 255/.8)'; }, true); for (const n of ['pointerup', 'pointercancel']) addEventListener(n, () => { d.style.background = 'rgb(255 255 255/.25)'; }, true); }""")
        c = g.context.new_cdp_session(g); f = lambda kind, *xs: c.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": [{"x": q, "y": w} for q, w in xs]})
        last = [size[0] * .6, size[1] * .5]
        def press(k, r, d):
            b_ = g.locator(".picture").nth(k).bounding_box(); x, y = b_["x"] + b_["width"] * r, b_["y"] + b_["height"] * d
            if small: g.touchscreen.tap(x, y)
            else: g.mouse.move(x, y, steps=18); g.wait_for_timeout(150); g.mouse.down(); g.wait_for_timeout(80); g.mouse.up()
        def drag(k, *ways):
            x, y = g.evaluate(HANDLE, k)
            if small: f("touchStart", (x, y)); g.wait_for_timeout(260)
            else: g.mouse.move(x, y, steps=18); g.wait_for_timeout(150); g.mouse.down()
            for dx, dy in ways:
                for n in range(1, 31):
                    a, b2 = x + dx * n / 30, y + dy * n / 30
                    f("touchMove", (a, b2)) if small else g.mouse.move(a, b2); g.wait_for_timeout(22)
                x, y = x + dx, y + dy
            f("touchEnd") if small else g.mouse.up()
        def turn(): swipe(g, 250, 14) if small else g.keyboard.press("ArrowRight"); 
        def skip(k): g.wait_for_function("(k) => { const s = document.getElementById('deck').children[k]; return 'drawn' in s.dataset && Math.abs(s.getBoundingClientRect().left) < 1; }", arg=k); g.wait_for_timeout(1100); g.evaluate("() => { const b = document.getElementById('time'); b.value = 1000; b.dispatchEvent(new Event('input')); }"); g.wait_for_timeout(300)
        h = .6 if small else 1
        press(0, .52, .5); g.wait_for_timeout(5000 if small else 9000); turn(); skip(1)
        drag(1, (0, 130 * h), (-60 * h, -230 * h), (20, 60)); g.wait_for_timeout(900); turn(); skip(2)
        press(2, .36, .6); g.wait_for_timeout(3300); press(2, .62, .3); g.wait_for_timeout(4200); turn(); skip(3)
        press(3, .45, .62); g.wait_for_timeout(4500); g.locator("input[value=means] + span").click(); g.wait_for_timeout(300); skip(3); drag(3, (-180 * h, 130 * h)); g.wait_for_timeout(4200); turn(); skip(4)
        if small: press(4, .53, .66)
        else:
            b_ = g.locator(".picture").nth(4).bounding_box()
            for n in range(50): g.mouse.move(b_["x"] + b_["width"] * (.3 + n * .009), b_["y"] + b_["height"] * (.42 + n * .004)); g.wait_for_timeout(40)
        g.wait_for_timeout(1500); turn(); skip(5)
        drag(5, (0, 120 * h), (0, -200 * h), (-10, 60)); g.wait_for_timeout(900); turn(); g.wait_for_timeout(1800); turn(); g.wait_for_timeout(1500)
        press(7, .3, .35); g.wait_for_timeout(7000); turn(); skip(8)
        drag(8, (-150 * h, -60 * h)); g.wait_for_timeout(6500); done(what[5:] + ".mp4", g)
    elif what == "prof":
        g = open_(412, 780, motion="no-preference", touch=True, sharp=2.6); c = g.context.new_cdp_session(g); c.send("Profiler.enable")
        for k, v in ((3, "means"), (3, "mixture"), (3, "density"), (2, None), (7, None)):
            g.evaluate("(k) => document.querySelectorAll('#marks button')[k].click()", k); g.wait_for_timeout(1500)
            if v: g.locator(f"input[value={v}] + span").click()
            g.wait_for_timeout(500)
            for fresh in (False, True):
                if fresh: b_ = g.locator(".picture").nth(k).bounding_box(); g.touchscreen.tap(b_["x"] + 250, b_["y"] + 230)
                else: g.evaluate("() => { const b = document.getElementById('time'); b.value = 0; b.dispatchEvent(new Event('input')); document.getElementById('play').click(); }")
                c.send("Emulation.setCPUThrottlingRate", {"rate": 4}); g.wait_for_timeout(300); c.send("Profiler.start"); g.wait_for_timeout(2500); r = c.send("Profiler.stop")["profile"]; names = {n["id"]: n for n in r["nodes"]}; took = {}; c.send("Emulation.setCPUThrottlingRate", {"rate": 1})
                for i, d in zip(r["samples"], r["timeDeltas"]):
                    f = names[i]["callFrame"]; key = f["functionName"] + " " + f["url"].split("/")[-1] + ":" + str(f["lineNumber"]); took[key] = took.get(key, 0) + d / 1000
                print("CHECK prof", k, v, fresh, [(a, round(b)) for a, b in sorted(took.items(), key=lambda x: -x[1])[:9]])
    elif what == "art":
        import http.server, threading
        # The preview as a viewer shows it: in a sandboxed frame, with a policy that lets in only its own files.
        class H(http.server.SimpleHTTPRequestHandler):
            def __init__(self, *a, **k): super().__init__(*a, directory=str(root / ".github/preview"), **k)
            def end_headers(self):
                self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self'"); super().end_headers()
            def log_message(self, *a):
                if " 404 " in " ".join(map(str, a)): print("CHECK missing", a)
            def do_GET(self):
                if self.path == "/frame":
                    self.send_response(200); http.server.BaseHTTPRequestHandler.send_header(self, "Content-Type", "text/html"); http.server.BaseHTTPRequestHandler.end_headers(self)
                    self.wfile.write(b"<body style='margin:0'><iframe src='/index.html' sandbox='allow-scripts allow-same-origin allow-popups' style='border:0;width:100vw;height:100vh'></iframe>"); return
                super().do_GET()
        threading.Thread(target=http.server.ThreadingHTTPServer(("127.0.0.1", 5050), H).serve_forever, daemon=True).start()
        for touch, (w, h) in ((True, (412, 740)), (False, (1280, 760))):
            c = b.new_context(viewport={"width": w, "height": h}, is_mobile=touch, has_touch=touch, reduced_motion="reduce"); g = c.new_page()
            g.on("pageerror", lambda e: print("CHECK ERROR", e)); g.on("console", lambda m: print("CHECK CONSOLE", m.text[:300]) if m.type == "error" else None)
            g.goto("http://127.0.0.1:5050/frame"); f = g.frames[1]; f.wait_for_selector("body[data-ready]", timeout=40000)
            for k in range(10):
                f.evaluate("(k) => document.querySelectorAll('#marks button')[k].click()", k); g.wait_for_timeout(1300)
                if k in (0, 2, 3, 7): (g.touchscreen.tap if touch else g.mouse.click)(w * (.55 if touch else .68), h * (.32 if touch else .45)); g.wait_for_timeout(900)
                print("CHECK art", w, k, f.locator("#told").inner_text(), "reset", f.locator("#deck > section").nth(k).get_by_role("button", name="Reset").count())
                if k in (0, 7, 9): keep(f"art-{w}-{k}", g)
    elif what.startswith("hands"):
        import re as _re
        HANDLE = _re.search(r'HANDLE = """(.*?)"""', (root / "backend/tests/browser/test_intro_live.py").read_text(), _re.S)[1]
        small = "phone" in what; light = "light" in what
        g = open_(412, 780, light, touch=True, sharp=2, motion="no-preference") if small else open_(1440, 900, light, motion="no-preference")
        def spot(k, r, d): b_ = g.locator(".picture").nth(k).bounding_box(); return b_["x"] + b_["width"] * (.5 + r), b_["y"] + b_["height"] * (.5 + d)
        def press(x, y): g.touchscreen.tap(x, y) if small else g.mouse.click(x, y)
        def tell(k): print("CHECK", what, k, g.locator("#told").inner_text(), "|", g.locator("#deck > section").nth(k).locator(".hold span").inner_text() if k < 9 else "")
        def drag(k, dx, dy, name):
            g.wait_for_timeout(7500)
            x, y = g.evaluate(HANDLE, k)
            if small:
                c = g.context.new_cdp_session(g); f = lambda kind, *xs: c.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": [{"x": q, "y": w} for q, w in xs]})
                f("touchStart", (x, y)); g.wait_for_timeout(250)
                for n in range(1, 13): f("touchMove", (x + dx * n / 12, y + dy * n / 12)); g.wait_for_timeout(16)
                g.wait_for_timeout(200); keep(name + "-held", g); tell(k); f("touchEnd"); c.detach()
            else:
                g.mouse.move(x, y); g.wait_for_timeout(100); g.mouse.down(); g.mouse.move(x + dx, y + dy, steps=12); g.wait_for_timeout(200); keep(name + "-held", g); tell(k); g.mouse.up()
        for k in range(9):
            if k: g.evaluate("(k) => document.querySelectorAll('#marks button')[k].click()", k); g.wait_for_timeout(1500)
            n = f"{what}-{k}"
            if k in (0, 2, 3, 7):
                g.wait_for_timeout(1000 if k != 2 else 7500); press(*spot(k, .02 if k == 0 else -.12, .02 if k == 0 else .1))
                if k == 2: g.wait_for_timeout(400); keep(n + "-a", g); press(*spot(k, .2, -.1))
                g.wait_for_timeout(2600); keep(n + "-b", g); tell(k); g.wait_for_timeout(6500); keep(n + "-c", g); tell(k)
            if k == 1: drag(k, 20, -120 if small else -190, n)
            if k == 3: g.locator("input[value=means] + span").click(); drag(k, -90, 60, n + "d")
            if k == 5: drag(k, 0, 90, n)
            if k == 8: drag(k, -80, -60, n)
            if k in (4, 6):
                g.wait_for_timeout(9000); b_ = spot(k, .08, .12)
                for dx in range(0, 200, 7):
                    press(b_[0] + dx, b_[1]) if small else g.mouse.move(b_[0] + dx, b_[1] + (dx if k == 6 else 0))
                    if k == 4 or dx > 60: break
                g.wait_for_timeout(200); keep(n, g); tell(k)
            if k in (1, 3, 5, 8): g.wait_for_timeout(2500); keep(n + "-e", g); tell(k); g.wait_for_timeout(5500); keep(n + "-f", g); tell(k)
    elif what == "hit":
        g = open_(1440, 900)
        print("CHECK hit", g.evaluate("""async () => { const T = await import('three'); window.log = [];
          const old = T.Raycaster.prototype.intersectObject; T.Raycaster.prototype.intersectObject = function (o, ...r) { const a = old.call(this, o, ...r); log.push(['ray', this.ray.origin.toArray(), this.ray.direction.toArray(), a.length, o.type, o.geometry?.attributes?.position?.count]); return a; };
          const f = document.querySelector('.picture'); for (const n of ['pointerdown', 'pointerup', 'pointercancel']) f.addEventListener(n, (e) => log.push([n, e.timeStamp, e.button, e.target.className]), true);
          f.querySelector('canvas').addEventListener('dblclick', (e) => log.push(['dbl', e.clientX, e.clientY])); return 1; }"""))
        b_ = g.locator(".picture").nth(0).bounding_box(); g.mouse.click(b_["x"] + b_["width"] * .38, b_["y"] + b_["height"] * .6); g.wait_for_timeout(800)
        print("CHECK hit", g.evaluate("JSON.stringify(log)")); print("CHECK hit", g.locator("#told").inner_text())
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
