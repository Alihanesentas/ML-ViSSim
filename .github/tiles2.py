"""Scratch: the small pictures of all screens of the lab for the library, each drawn in a frame of 8 to 5."""
import io, os
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright
S = "http://127.0.0.1:5011/"; OUT = Path("shots/tiles"); OUT.mkdir(parents=True, exist_ok=True)
READY = "document.body && !document.body.hasAttribute('aria-busy') && window.desk?.board.model"
WHAT = [("features", 0), ("predictions", 0), ("ready", 0), ("checks", 0), ("compare", 0), ("groups", 0), ("odd", 0), ("data", 0), ("table", 0), ("training", 0), ("loss", 0), ("maths", 0), ("finder", 2), ("equation", 14), ("basins", 1), ("interval", 4), ("search", 1), ("draw", 1), ("experiments", 1)]
only = [x for x in os.environ.get("ONLY", "").split(",") if x]
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
    for theme, end in (("dark", ""), ("light", "-light")):
        c = b.new_context(viewport=dict(width=1440, height=900), device_scale_factor=2); c.set_default_timeout(90000)
        c.add_init_script("localStorage.setItem('intro','seen'); for (const k of ['playground','lab','desk']) localStorage.setItem('tour-' + k, 'seen');" + (f"localStorage.setItem('theme','{theme}')" if theme == "light" else ""))
        at = None
        for name, number in WHAT:
            if only and name not in only: continue
            try:
                if at != number: 
                    if at is not None: q.close()
                    q = c.new_page(); q.on("pageerror", lambda e: print("PAGEERROR", str(e)[:200])); q.goto(S + f"playground.html?example={number}"); q.wait_for_function(READY); q.wait_for_timeout(1500); at = number
                rest = lambda ms=900: (q.wait_for_timeout(ms), q.wait_for_function(READY), q.wait_for_timeout(ms))
                if name == "experiments":
                    for l in ("a * x + b", "a * sin(b * x) + c", "a * sin(b * x)"): q.evaluate("(f) => page.acts.dropLoss({ formula: f })", l); rest()
                leaf = {"draw": ["draw", {"kind": "classes", "pattern": "moons"}]}.get(name, name)
                q.evaluate("(l) => { desk.layout = { row: [l] }; desk.put({ model: desk.board.model }); }", leaf)
                # The body of the screen is as large as the picture, whatever its head needs.
                q.evaluate("""(n) => { document.querySelector('#frame')?.remove(); const s = Object.assign(document.createElement('style'), { id: 'frame' }); document.head.append(s);
                    const rule = (h) => { s.textContent = `[data-screen=${n}].screen { position: fixed !important; left: 0 !important; top: 0 !important; width: 548px !important; height: ${h}px !important; z-index: 99; }`; }; rule(380);
                    const body = document.querySelector(`#screens [data-screen=${n}] .body`); rule(380 + Math.round(body.clientWidth / 1.6) - body.clientHeight); }""", name)
                rest(1500)
                if name in ("ready", "finder", "groups", "odd", "interval", "checks", "data"): q.wait_for_timeout(5000)
                said = f"document.querySelector('#screens [data-screen={name}] .said')?.textContent ?? ''"
                if name == "compare": q.evaluate("[...document.querySelectorAll('#screens [data-screen=compare] button')].find((one) => /Run 5-fold/.test(one.textContent)).click()"); q.wait_for_function(f"/RMSE|misclass/.test({said})", timeout=150000)
                if name == "basins": q.evaluate("[...document.querySelectorAll('#screens [data-screen=basins] button')].find((one) => /grid of initial/.test(one.textContent)).click()"); q.wait_for_function(f"/from 625/.test({said})", timeout=150000)
                if name == "search":
                    q.evaluate("(() => { const all = document.querySelectorAll('#screens [data-screen=search] input[type=checkbox]'); if (!all[0].checked) all[0].click(); })()"); q.wait_for_timeout(300)
                    q.evaluate("(() => { const all = document.querySelectorAll('#screens [data-screen=search] input[type=checkbox]'); if (!all[4].checked) all[4].click(); })()"); q.wait_for_timeout(300)
                    q.locator("#screens [data-screen=search] select").first.select_option("24"); q.evaluate("[...document.querySelectorAll('#screens [data-screen=search] button')].find((one) => /Run 24/.test(one.textContent)).click()"); q.wait_for_function(f"{said}.includes('24 of 24')", timeout=180000)
                if name == "experiments": 
                    for k in (2, 3, 4): q.evaluate("(k) => { const one = document.querySelector(`#screens [data-screen=experiments] [aria-label='Select experiment ${k}']`); if (!one.checked) one.click(); }", k); q.wait_for_timeout(300)
                if name != "basins": q.evaluate("(n) => page.go(n)", 9999 if name not in ("loss",) else 9999)
                q.wait_for_timeout(1500); q.mouse.move(1400, 880); q.wait_for_timeout(300)
                box = q.locator(f"#screens [data-screen={name}] .body").first.bounding_box(); room = 8 if box["width"] < 530 else 0; box = dict(x=box["x"] - room, y=box["y"] - room / 1.6, width=box["width"] + 2 * room, height=(box["width"] + 2 * room) / 1.6)
                im = Image.open(io.BytesIO(q.screenshot(clip=box))).convert("RGB"); im.resize((400, 250), Image.LANCZOS).save(OUT / f"{name}{end}.webp", quality=84, method=6); im.save(OUT / f"large-{name}{end}.webp", quality=80); print("ok", theme, name, im.size, flush=True)
            except Exception as e: print("ERROR", theme, name, str(e)[:300].replace("\n", " ~ "), flush=True)
        q.close(); c.close()
    b.close()
