"""Scratch: the lab with a simulation and the screen Math. shots.py DIR PREFIX"""
import base64, io, json, os, re, subprocess, sys, time, urllib.request
from PIL import Image
from playwright.sync_api import sync_playwright
where, prefix = sys.argv[1], sys.argv[2]
want = json.load(open(os.path.dirname(os.path.abspath(__file__)) + "/shots.json"))
port = 5311 if prefix == "sonra" else 5312
srv = subprocess.Popen([sys.executable, "-c", f"import sys; sys.path.insert(0,'.'); from app import create_app; create_app().run(port={port}, threaded=True)"], cwd=where + "/backend", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
home = f"http://127.0.0.1:{port}/"
for _ in range(60):
    try: urllib.request.urlopen(home + "health"); break
    except Exception: time.sleep(0.5)
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-gl=swiftshader", "--enable-unsafe-swiftshader"])
    for one in want:
        light = one.get("light"); pg = b.new_page(viewport={"width": one.get("w", 1360), "height": one.get("h", 760)}, device_scale_factor=1.5)
        name = one["name"]; tag = f"{prefix}-{one.get('file', name)}"
        pg.on("pageerror", lambda e, t=tag: print("ERROR", t, str(e)[:300])); pg.on("console", lambda m, t=tag: print("CON", t, m.text[:300]) if m.type == "error" else None)
        try:
            pg.goto(home + "playground.html"); pg.wait_for_function("window.desk?.board.table", timeout=60000)
            if light: pg.click("#theme")
            pg.evaluate("([n, s]) => { desk.layout = { row: [s ? [n, s] : n, 'maths'], sizes: one = [3, 2] }; }".replace("one = ", ""), [name, one.get("settings")])
            frame = pg.frame_locator(f"[data-screen={name}] iframe")
            frame.locator("body:not([aria-busy])").wait_for(timeout=90000)
            pg.wait_for_function("(n) => { const f = document.querySelector(`[data-screen=${n}] iframe`); return Number(f.contentDocument.getElementById('time').max) > 1 }", arg=name, timeout=60000)
            pg.wait_for_timeout(700)
            if "at" in one:
                pg.evaluate("([n, at]) => { const bar = document.querySelector(`[data-screen=${n}] .own-bar input`); bar.value = Math.round(at * bar.max); bar.dispatchEvent(new Event('input', { bubbles: true })); }", [name, one["at"]])
            pg.locator(f"[data-screen={name}] header h2").click()
            if prefix == "sonra": pg.wait_for_selector("[data-screen=maths] .term", timeout=20000)
            for k in one.get("open", []): pg.locator("[data-screen=maths] button.of").nth(k).click()
            pg.wait_for_timeout(1200)
        except Exception as e: print("ERROR", tag, str(e)[:400])
        print("ROW", tag, json.dumps(pg.evaluate("() => { const m = document.querySelector('[data-screen=maths]'); return [m?.querySelector('.said')?.textContent, m?.querySelectorAll('.term').length, [...(m?.querySelectorAll('.term')??[])].filter(t=>t.scrollWidth>t.clientWidth+1).length] }")))
        im = Image.open(io.BytesIO(pg.screenshot())).convert("RGB"); o = io.BytesIO(); im.save(o, "WEBP", quality=88); t = base64.b64encode(o.getvalue()).decode()
        for k in range(0, len(t), 20000): print("PART", tag + ".webp", t[k:k + 20000])
        pg.close()
    b.close()
srv.terminate()
