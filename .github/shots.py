"""Scratch: pictures of the drawing."""
import base64, functools, io, os, sys, threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from PIL import Image
from playwright.sync_api import sync_playwright
class Q(SimpleHTTPRequestHandler):
    def log_message(self, *a): pass
srv = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Q, directory="frontend")); threading.Thread(target=srv.serve_forever, daemon=True).start()
W = [("test-wave", "view=test&data=wave", 1440, 920), ("test-people-light", "view=test&data=people&light=1", 1440, 960), ("why", "view=why&data=wave&step=40&tree=13", 1440, 920), ("code", "view=code&data=wave", 1440, 920), ("layers", "view=layers", 1100, 400), ("test-wave-light", "view=test&data=wave&light=1", 1440, 920), ("test-people", "view=test&data=people", 1440, 960), ("why-light", "view=why&data=wave&step=40&tree=13&light=1", 1440, 920), ("phone", "view=test&data=wave", 390, 844)]
with sync_playwright() as p:
    b = p.chromium.launch()
    for name, url, w, h in W:
        pg = b.new_page(viewport={"width": w, "height": h}, device_scale_factor=1.5 if w > 500 else 2)
        pg.on("pageerror", lambda e: print("ERROR", name, e)); pg.on("console", lambda m: print("CON", name, m.text[:300]) if m.type == "error" else None)
        pg.goto(f"http://127.0.0.1:{srv.server_port}/model-lab.html?{url}")
        try: pg.wait_for_selector("[data-ready]", timeout=15000)
        except Exception as e: print("ERROR", name, "not ready")
        pg.wait_for_timeout(500)
        for bad in pg.evaluate("[...document.querySelectorAll('#setup,#facts,#record [role=tabpanel],#stage .plate')].filter(e=>e.scrollHeight>e.clientHeight+2).map(e=>(e.id||e.className||'panel')+' '+e.scrollHeight+'>'+e.clientHeight)"): print("CHECK", name, bad)
        raw = pg.screenshot(full_page=w < 500 or name == "layers"); im = Image.open(io.BytesIO(raw)).convert("RGB"); o = io.BytesIO(); im.save(o, "WEBP", quality=88); t = base64.b64encode(o.getvalue()).decode()
        for k in range(0, len(t), 20000): print("PART", name + ".webp", t[k:k + 20000])
        pg.close()
