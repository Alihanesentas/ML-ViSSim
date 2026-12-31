"""Scratch: pictures of the split. shots.py DIR PREFIX"""
import base64, io, math, os, random, subprocess, sys, time, urllib.request
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
where, prefix = sys.argv[1], sys.argv[2]; new = prefix == "sonra"
port = 5311 if new else 5312
srv = subprocess.Popen([sys.executable, "-c", f"import sys; sys.path.insert(0,'.'); from app import create_app; create_app().run(port={port}, threaded=True)"], cwd=where + "/backend", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
home = f"http://127.0.0.1:{port}/"
for _ in range(60):
    try: urllib.request.urlopen(home + "health"); break
    except Exception: time.sleep(0.5)
rng = np.random.default_rng(1); x = np.sort(rng.uniform(-3, 3, 60)); y = np.sin(1.6 * x) + 0.45 * rng.normal(size=60)
CSV = "hour,load\n" + "\n".join(f"{a:.3f},{b:.3f}" for a, b in zip(x, y))
F = [0.5, -0.3, 0.8, -0.6, 0.2, -0.9, 0.4]
first = lambda k: F[k] if k < 7 else round(((k * 0.618) % 1) * 2 - 1, 2)
names = [f"{n}{i}" for i in range(1, 9) for n in "vab"] + ["c"]
READY = "!document.body.hasAttribute('aria-busy') && window.desk?.board.model"
def ready(pg): pg.wait_for_timeout(300); pg.wait_for_function(READY, timeout=60000); pg.wait_for_timeout(900)
def shot(pg, tag):
    im = Image.open(io.BytesIO(pg.screenshot())).convert("RGB"); o = io.BytesIO(); im.save(o, "WEBP", quality=88); t = base64.b64encode(o.getvalue()).decode()
    for k in range(0, len(t), 20000): print("PART", f"{prefix}-{tag}.webp", t[k:k + 20000])
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-gl=swiftshader", "--enable-unsafe-swiftshader"])
    for size, light in ((1440, 0), (1440, 1), (390, 0), (390, 1)):
        phone = size < 640; tag = f"{'telefon' if phone else 'masaustu'}{'-acik' if light else ''}"
        ctx = b.new_context(viewport={"width": size, "height": 780 if phone else 900}, is_mobile=phone, has_touch=phone, device_scale_factor=2 if phone else 1.25); pg = ctx.new_page()
        pg.on("pageerror", lambda e, t=tag: print("ERROR", t, str(e)[:300])); pg.on("console", lambda m, t=tag: print("CON", t, m.text[:300]) if m.type == "error" else None)
        try:
            if light: pg.add_init_script("localStorage.setItem('theme', 'light')")
            pg.goto(home + "playground.html"); ready(pg)
            if light and pg.evaluate("document.documentElement.dataset.theme") != "light": pg.evaluate("document.querySelector('#theme').click()")
            pg.set_input_files("#file", {"name": "load.csv", "mimeType": "text/csv", "buffer": CSV.encode()}); ready(pg)
            pg.evaluate("([names, first]) => { page.state.plan.steps = 120; page.acts.useFormula('sum(i, 1, 8, v[i]*tanh(a[i]*hour + b[i])) + c', Object.fromEntries(names.map((n, k) => [n, first[k]])), 'a network'); }", [names, [first(k) for k in range(25)]]); ready(pg)
            if not phone:
                pg.evaluate("desk.layout = { row: [{ column: ['loss', 'maths'] , sizes: [3, 2] }, { column: ['features', 'training'] }], sizes: [3, 2] }"); ready(pg)
                pg.locator("[data-screen=loss] header h2").click(); pg.locator("#table-controls").scroll_into_view_if_needed(); pg.evaluate("document.querySelector('#data-part').scrollIntoView({block: 'start'})"); pg.wait_for_timeout(500); shot(pg, tag)
                if new:
                    pg.locator("[data-screen=loss] svg.plot circle[fill=transparent]").click(force=True); pg.wait_for_timeout(900); shot(pg, tag + "-en-iyi-adim")
                    pg.evaluate("document.querySelector('#add').click()"); ready(pg); shot(pg, tag + "-iki-algoritma")
                    pg.locator("input[name=source][value=made]").evaluate("one => one.click()"); ready(pg); pg.evaluate("document.querySelector('#made-split')?.scrollIntoView({block: 'center'})"); pg.wait_for_timeout(300); shot(pg, tag + "-formul")
            else:
                pg.evaluate("(document.querySelector('#foot button') ?? document.querySelector('.fold'))?.click()"); pg.wait_for_timeout(500)
                pg.evaluate("document.querySelector('#data-part.shut legend button')?.click()"); pg.evaluate("document.querySelector('#table-controls').scrollIntoView({block: 'center'})"); pg.wait_for_timeout(600); shot(pg, tag + "-ayar")
                if new:
                    pg.locator("#table-split .text").tap(); pg.wait_for_timeout(1200); shot(pg, tag + "-loss")
                    print("ROW", tag, pg.evaluate("() => ['.split-bar', '.split-parts input', '.split > .text'].map((s) => { const r = document.querySelector(s).getBoundingClientRect(); return [s, Math.round(r.width), Math.round(r.height)].join(' ') }).join(', ')"))
                else:
                    pg.evaluate("document.querySelector('#foot button')?.click(); desk.add('loss')"); pg.wait_for_timeout(1200); shot(pg, tag + "-loss")
            print("ROW", tag, pg.locator("[data-screen=loss] .said").first.text_content())
        except Exception as e: print("ERROR", tag, str(e)[:600]); shot(pg, tag + "-hata")
        ctx.close()
    b.close()
srv.terminate()
