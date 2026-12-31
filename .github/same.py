"""Scratch: whether the desk looks as on main, pixel by pixel. Two servers: 5011 this branch, 5012 main."""
import io, json
from PIL import Image, ImageChops
from playwright.sync_api import sync_playwright
READY = "!document.body.hasAttribute('aria-busy') && window.desk?.board.model"
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
    for w, h, theme, act in ((1440, 900, "dark", ""), (1440, 900, "light", "shelf"), (1024, 768, "dark", ""), (1024, 768, "dark", "shelf"), (760, 1000, "light", ""), (1280, 800, "dark", "formula"), (1280, 800, "dark", "tour")):
        ims, marks = [], []
        for port in (5012, 5012, 5011):
            c = b.new_context(viewport={"width": w, "height": h}, reduced_motion="reduce"); c.add_init_script(f"localStorage.setItem('theme','{theme}');localStorage.setItem('tour-note','seen')"); q = c.new_page(); q.goto(f"http://127.0.0.1:{port}/playground.html"); q.wait_for_function(READY, timeout=60000); q.wait_for_timeout(1800)
            if act == "shelf": q.click("#plus")
            if act == "formula": q.click("#fold")
            if act == "tour": q.click("#tour")
            q.wait_for_timeout(1200); ims.append(Image.open(io.BytesIO(q.screenshot())).convert("RGB")); marks.append(q.evaluate("[...document.querySelectorAll('main *')].filter(e=>e.checkVisibility()).length")); c.close()
        d = [ImageChops.difference(ims[0], one) for one in ims[1:]]
        far = [sum(n for v, n in enumerate(x.convert("L").histogram()) if v > 12) for x in d]
        print("NOTE", w, h, theme, act, "pixels off, main to main and main to branch:", far, d[1].getbbox(), marks)
