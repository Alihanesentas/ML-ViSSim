"""Scratch: the introduction in pictures."""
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
def swipe(page, far, ms=16):
    w, h = page.viewport_size["width"], page.viewport_size["height"]; c = page.context.new_cdp_session(page); x, y = w * .5, h * (.75 if far > 0 else .3)
    f = lambda kind, *ys: c.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": [{"x": x, "y": q} for q in ys]})
    f("touchStart", y)
    for k in range(1, 13): f("touchMove", y - far * k / 12); page.wait_for_timeout(ms)
    f("touchEnd"); c.detach()
def keep(name, page):
    im = Image.open(io.BytesIO(page.screenshot())).convert("RGB"); out = io.BytesIO(); im.save(out, "WEBP", quality=82); put(name + ".webp", out.getvalue())
LOOK = """() => { const s = document.querySelectorAll('#pages > section')[document.body.dataset.part - 1], w = s.querySelector('.words');
 return `part ${document.body.dataset.part} words ${w.scrollHeight} of ${w.clientHeight} wide ${document.documentElement.scrollWidth} ` + [...s.querySelectorAll('.screen')].map((e) => `${e.id} ${e.offsetWidth}x${e.offsetHeight} body ${e.querySelector('.body').scrollHeight}/${e.querySelector('.body').clientHeight}`).join(', '); }"""
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
    def open_(w, h, light=False, motion="reduce", touch=False, sharp=1, **more):
        c = b.new_context(viewport={"width": w, "height": h}, is_mobile=touch, has_touch=touch, device_scale_factor=sharp, reduced_motion=motion, **more); g = c.new_page()
        g.on("pageerror", lambda e: print("CHECK ERROR", what, e)); g.on("console", lambda m: print("CHECK CONSOLE", m.text[:200]) if m.type == "error" else None)
        if light: g.add_init_script("localStorage.setItem('theme','light')")
        g.goto("http://127.0.0.1:5000/intro.html"); g.wait_for_selector("body[data-ready]", timeout=20000); g.wait_for_timeout(1200); return g
    def film(name, g, w, h, move):
        for k in range(6):
            g.wait_for_timeout([7600, 3200, 3800, 3600, 7800, 3000][k])
            if k == 3:
                for value in ("outliers", "shifted", "absolute"): g.locator(f"input[value={value}] + span").click(); g.wait_for_timeout(3600)
            if k < 5: move()
        g.context.close(); subprocess.run(f"ffmpeg -loglevel error -i /tmp/v/*.webm -c:v libx264 -crf 23 -pix_fmt yuv420p -movflags +faststart /tmp/v.mp4", shell=True, check=True); put(name, Path("/tmp/v.mp4").read_bytes())
    if what == "live":
        for w, h, touch in ((412, 771, True), (1280, 760, False)):
            c = b.new_context(viewport={"width": w, "height": h}, is_mobile=touch, has_touch=touch, device_scale_factor=2 if touch else 1); g = c.new_page()
            g.on("pageerror", lambda e: print("CHECK ERROR", e)); g.on("requestfailed", lambda r: print("CHECK LOST", r.url[-80:])); g.on("response", lambda r: r.status >= 400 and print("CHECK BAD", r.status, r.url[-80:]))
            g.goto("https://raw.githack.com/Alihanesentas/ml-vissim/preview/intro-lab/intro.html"); g.wait_for_timeout(4000); print("CHECK", g.title(), g.url)
            if not g.locator("#turn").count(): g.get_by_text("Open the page").first.click(); g.wait_for_timeout(6000)
            g.wait_for_timeout(9000); print("CHECK READY", g.evaluate("[document.body.dataset.ready, document.body.dataset.part, document.title]")); keep(f"live-{w}-0", g)
            for k in range(3): swipe(g, 460) if touch else g.mouse.wheel(0, 100); g.wait_for_timeout(1500)
            g.wait_for_timeout(4000); print("CHECK", g.evaluate(LOOK)); keep(f"live-{w}-1", g)
            for k in range(2): g.locator("#next").click(); g.wait_for_timeout(900)
            keep(f"live-{w}-2", g); g.locator("section:last-child").get_by_text("Open the lab").click(); g.wait_for_timeout(15000); print("CHECK", g.title(), g.url); keep(f"live-{w}-3", g)
            g.goto("https://raw.githack.com/Alihanesentas/ml-vissim/preview/intro-lab/guide.html#steps"); g.wait_for_timeout(2500); g.get_by_text("Gradient descent, step by step").first.click(); g.wait_for_timeout(4000); print("CHECK", g.title(), g.url); keep(f"live-{w}-4", g)
    elif what == "record": put("sine.json", (here / "assets/intro/sine.json").read_bytes())
    elif what == "film-desk":
        g = open_(1280, 760, motion="no-preference", record_video_dir="/tmp/v", record_video_size={"width": 1280, "height": 760}); g.mouse.move(700, 400)
        film("desk.mp4", g, 1280, 760, lambda: g.mouse.wheel(0, 100))
    elif what == "film-phone":
        g = open_(390, 760, motion="no-preference", touch=True, record_video_dir="/tmp/v", record_video_size={"width": 390, "height": 760}); film("phone.mp4", g, 390, 760, lambda: swipe(g, 400, 25))
    else:
        w, h, light, touch, sharp = {"desk": (1440, 860, False, False, 1), "light": (1280, 760, True, False, 1), "tablet": (820, 1100, False, True, 1), "phone": (390, 760, False, True, 2), "small": (360, 640, True, True, 2), "side": (844, 390, False, True, 1)}[what]
        if what == "desk": put("sine.json", (here / "assets/intro/sine.json").read_bytes())
        g = open_(w, h, light, touch=touch, sharp=sharp)
        for k in range(1, 7):
            print("CHECK", what, g.evaluate(LOOK)); keep(f"{what}-{k}", g)
            if k == 4: g.locator("input[value=outliers] + span").click(); g.locator("input[value=shifted] + span").click(); g.wait_for_timeout(500); keep(f"{what}-4b", g)
            if k < 6: (swipe(g, h * .6) if touch else g.mouse.wheel(0, 100) or g.keyboard.press("PageDown") if k % 2 else g.keyboard.press("PageDown")); g.wait_for_timeout(1000)
    b.close()
