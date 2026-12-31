"""Scratch: the introduction on a phone, before and now, moved with a finger."""
import base64, io, os, subprocess, sys, time
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright
root = Path(__file__).parents[1]; what = os.environ["PART"]
def put(name, raw):
    text = base64.b64encode(raw).decode()
    for k in range(0, len(text), 20000): print("PART", name, text[k:k + 20000])
here = root / "frontend"
if what == "before":
    subprocess.run("git fetch -q --depth 1 origin main && git worktree add /tmp/before FETCH_HEAD", shell=True, cwd=root, check=True); here = Path("/tmp/before/frontend")
subprocess.Popen([sys.executable, "-m", "http.server", "5000", "--bind", "127.0.0.1"], cwd=here, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); time.sleep(1)
def swipe(page, far, ms=16):
    w, h = page.viewport_size["width"], page.viewport_size["height"]; c = page.context.new_cdp_session(page); x, y = w * .8, h * (.75 if far > 0 else .3)
    f = lambda kind, *ys: c.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": [{"x": x, "y": q} for q in ys]})
    f("touchStart", y)
    for k in range(1, 13): f("touchMove", y - far * k / 12); page.wait_for_timeout(ms)
    f("touchEnd"); c.detach()
def keep(name, page):
    im = Image.open(io.BytesIO(page.screenshot())).convert("RGB"); out = io.BytesIO(); im.save(out, "WEBP", quality=80); put(name + ".webp", out.getvalue())
LOOK = """() => { const s = document.querySelectorAll('article section')[document.body.dataset.part - 1], a = document.querySelector('article');
 return `part ${document.body.dataset.part} section ${s.offsetHeight} of ${a.clientHeight} frame ${s.querySelector('.frame')?.clientHeight} words ${[...s.children].at(-1).scrollHeight} wide ${document.documentElement.scrollWidth} ${s.querySelector('.topic') ? [...s.querySelectorAll('p, .topics-row, .topics-row button, #titles')].slice(0, 5).map((e) => e.className + ' ' + e.tagName + ' ' + Math.round(e.getBoundingClientRect().top) + ' ' + e.offsetHeight + ' ' + getComputedStyle(e).margin).join('; ') : ''}`; }"""
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
    def phone(w, h, light=False, motion="reduce", **more):
        c = b.new_context(viewport={"width": w, "height": h}, is_mobile=True, has_touch=True, device_scale_factor=more.pop("sharp", 1), reduced_motion=motion, **more); g = c.new_page()
        g.on("pageerror", lambda e: print("CHECK ERROR", what, e)); g.on("console", lambda m: print("CHECK CONSOLE", m.text[:200]) if m.type == "error" else None)
        if light: g.add_init_script("localStorage.setItem('theme','light')")
        g.goto("http://127.0.0.1:5000/intro.html"); g.wait_for_selector("body[data-part]"); g.wait_for_timeout(1200); return g
    if what == "live":
        c = b.new_context(viewport={"width": 412, "height": 771}, is_mobile=True, has_touch=True, device_scale_factor=2); g = c.new_page()
        g.on("pageerror", lambda e: print("CHECK ERROR", e)); g.on("requestfailed", lambda r: print("CHECK LOST", r.url[-80:]))
        g.goto("https://raw.githack.com/Alihanesentas/ml-vissim/preview/intro/intro.html"); g.wait_for_timeout(4000); print("CHECK", g.title(), g.url); keep("live-0", g)
        for one in g.locator("a, button").all()[:6]: print("CHECK LINK", one.inner_text()[:60])
        if not g.locator("#turn").count():
            g.get_by_text("Open the page").first.tap(); g.wait_for_timeout(6000); print("CHECK", g.title(), g.url)
        keep("live-1", g)
        for k in range(4): swipe(g, 460); g.wait_for_timeout(1500)
        g.wait_for_timeout(6000); print("CHECK", g.evaluate(LOOK), g.locator("#walked").inner_text()); keep("live-2", g)
        for k in range(6): g.locator("#next").tap(); g.wait_for_timeout(900)
        g.get_by_text("Open the lab").tap(); g.wait_for_timeout(15000); print("CHECK", g.title(), g.url); keep("live-3", g)
    elif what == "before":
        g = phone(390, 760)
        for k in range(12): keep(f"before-{k:02d}", g); print("CHECK", what, k, g.evaluate("[document.body.dataset.part, scrollY]")); swipe(g, 330); g.wait_for_timeout(700)
    elif what == "video":
        g = phone(390, 760, motion="no-preference", record_video_dir="/tmp/v", record_video_size={"width": 390, "height": 760})
        for k in range(1, 11):
            g.wait_for_timeout(6500 if k - 1 in (4, 5, 6) else 1500); swipe(g, 330, 25); print("CHECK", g.evaluate(LOOK))
        g.wait_for_timeout(1500); g.context.close()
        subprocess.run("ffmpeg -loglevel error -i /tmp/v/*.webm -c:v libx264 -crf 24 -pix_fmt yuv420p -movflags +faststart /tmp/v.mp4", shell=True, check=True); put("phone.mp4", Path("/tmp/v.mp4").read_bytes())
    elif what == "desk":
        for name, w, h, light in (("desk", 1280, 760, False), ("tablet", 820, 1100, True)):
            g = b.new_page(viewport={"width": w, "height": h}, reduced_motion="reduce"); g.on("pageerror", lambda e: print("CHECK ERROR", e)); g.goto("http://127.0.0.1:5000/intro.html"); g.wait_for_timeout(1200)
            for k in (0, 2, 4, 8, 9):
                g.evaluate("(k) => { const s = document.querySelectorAll('article section')[k]; scrollTo(0, s.offsetTop + .5 * (s.offsetHeight - innerHeight)); }", k); g.wait_for_timeout(900); keep(f"{name}-{k + 1:02d}", g)
    else:
        w, h, light = {"phone": (390, 760, False), "small": (360, 640, False), "tall": (412, 915, True), "side": (844, 390, False)}[what]
        g = phone(w, h, light, sharp=2 if what == "phone" else 1)
        for k in range(1, 12):
            print("CHECK", what, g.evaluate(LOOK)); keep(f"{what}-{k:02d}", g)
            if k < 11: swipe(g, h * .4); g.wait_for_timeout(900)
    b.close()
