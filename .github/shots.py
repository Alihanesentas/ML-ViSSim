"""Scratch: the clip, the pictures of the README and the picture of a shared link."""
import base64, io, subprocess
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright
S = "http://127.0.0.1:5011/"; OUT = Path("shots/readme"); OUT.mkdir(parents=True, exist_ok=True); F = Path("frames"); F.mkdir(exist_ok=True)
READY = "document.body && !document.body.hasAttribute('aria-busy') && window.desk?.board.model"
SEEN = "localStorage.setItem('intro','seen'); for (const k of ['two-numbers','whole-network','learning-agent','playground','lab','desk']) localStorage.setItem('tour-' + k, 'seen')"
STEP = "(s) => { const t = document.querySelector('#time'); t.value = s; t.dispatchEvent(new Event('input', { bubbles: true })); }"
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
    def fresh(size=(1440, 900), scale=1, light=False):
        c = b.new_context(viewport=dict(width=size[0], height=size[1]), device_scale_factor=scale); c.set_default_timeout(60000); c.add_init_script(SEEN + (";localStorage.setItem('theme','light')" if light else ""))
        q = c.new_page(); q.on("pageerror", lambda e: print("PAGEERROR", str(e)[:300])); q.goto(S + "playground.html"); q.wait_for_function(READY); q.wait_for_timeout(2500); return q
    grab = lambda q: Image.open(io.BytesIO(q.screenshot())).convert("RGB")
    def example(q, name): q.select_option("#example", label=name); q.wait_for_timeout(400); q.wait_for_function(READY); q.wait_for_timeout(2500)
    def step(name, act):
        try: act()
        except Exception as e: print("ERROR", name, str(e)[:400])
    def clip():
        q = fresh(); print("time", q.evaluate("(() => { const t = document.querySelector('#time'); return [t.tagName, t.min, t.max, t.value].join() })()"))
        last = int(q.evaluate("document.querySelector('#time').max")); n = 0
        ks = [round(last * (k / 60) ** 1.8) for k in range(61)]
        for k in ks: q.evaluate(STEP, k); q.wait_for_timeout(120); grab(q).save(F / f"{n:03}.png"); n += 1
        im = grab(q)
        for _ in range(14): im.save(F / f"{n:03}.png"); n += 1
        for w, c in ((1000, 256), (960, 200)):
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "10", "-i", str(F / "%03d.png"), "-vf", f"scale={w}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors={c}:stats_mode=full[p];[b][p]paletteuse=dither=sierra2_4a:diff_mode=rectangle", str(OUT / f"lab-{w}.gif")], check=True)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "10", "-i", str(F / "%03d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-vf", "fps=30", str(OUT / "lab.mp4")], check=True)
        for k in (0, 25, 60): Image.open(F / f"{k:03}.png").save(OUT / f"frame-{k}.png")
        for f in OUT.glob("lab*"): print("SIZE", f.name, f.stat().st_size)
    def pictures():
        q = fresh((1440, 900), 1, True); grab(q).save(OUT / "lab-light.png", optimize=True)
        q = fresh(); example(q, "Logistic growth"); end = q.locator("#spans input").nth(2); end.fill("5"); end.press("Enter"); q.wait_for_function("desk.board.table.spans.t[1] > 4"); q.wait_for_function(READY); q.wait_for_timeout(2500)
        q.get_by_role("tab", name="Problems").click(); q.wait_for_timeout(2500); q.evaluate("page.go(99999)"); q.wait_for_timeout(800); grab(q).save(OUT / "lab-equation.png", optimize=True)
    def shared():
        q = fresh((1300, 900), 1.5); q.locator("[data-screen=training] header [aria-label^=Enlarge]").click(); q.wait_for_timeout(3000); grab(q).save(OUT / "training-large.png")
        im = q.locator("[data-screen=training] canvas").first; box = im.bounding_box(); print("canvas", box); w = grab(q); f = 1.5; w.crop([int(f * v) for v in (box["x"], box["y"], box["x"] + box["width"], box["y"] + box["height"])]).save("frontend/shared.png")
        Path("frontend/shared.html").write_text('''<!DOCTYPE html><html><head><meta charset="utf-8"><link rel="stylesheet" href="css/style.css"><link rel="stylesheet" href="css/look.css"><style>
          body { margin: 0; width: 1200px; height: 630px; overflow: hidden; background: #141414; position: relative; display: block; } img { position: absolute; right: -40px; top: 50%; height: 700px; translate: 0 -50%; mask-image: linear-gradient(90deg, transparent, #000 22%); }
          h1 { position: absolute; left: 64px; top: 214px; margin: 0; font: 600 76px "STIX Two Text"; color: #fff; } p { position: absolute; left: 66px; top: 318px; width: 400px; margin: 0; font: 400 29px/1.38 Barlow; color: #b9b9b9; }</style></head>
          <body><img src="shared.png"><h1>ML-ViSSim</h1><p>Interactive machine learning simulations that run in the browser.</p></body></html>''')
        c = b.new_context(viewport=dict(width=1200, height=630)); g = c.new_page(); g.goto(S + "shared.html"); g.evaluate("document.fonts.ready"); g.wait_for_timeout(800); grab(g).save(OUT / "preview.png", optimize=True)
    def phone():
        h = dict(p.devices["Pixel 7"]); h.pop("default_browser_type"); c = b.new_context(**h); c.add_init_script(SEEN); c.set_default_timeout(60000); q = c.new_page(); q.goto(S + "playground.html"); q.wait_for_function(READY); q.wait_for_timeout(2500); grab(q).save(OUT / "phone-1.png")
        for k, n in ((2, "Math"), (3, "Training")): q.locator(f".docktabs [role=tab]:text-is('{n}')").tap(); q.wait_for_timeout(2500); grab(q).save(OUT / f"phone-{k}.png")
        whole = Image.new("RGB", (1440, 900), (19, 19, 19))
        for k in (1, 2, 3): im = Image.open(OUT / f"phone-{k}.png").convert("RGB"); im = im.resize((round(im.width * 900 / im.height), 900), Image.LANCZOS); whole.paste(im, (720 + round((k - 2) * 468) - im.width // 2, 0))
        whole.save(OUT / "lab-phone.png", optimize=True)
    def docs():
        BUSY = "!document.body.hasAttribute('aria-busy')"
        def take(name, address, example=None, then=None, at=1.0, more=None):
            c = b.new_context(viewport=dict(width=1440, height=900)); c.set_default_timeout(60000); c.add_init_script(SEEN); g = c.new_page(); g.on("pageerror", lambda e: print("PAGEERROR", name, str(e)[:200]))
            try:
                g.goto(S + address); g.wait_for_function(BUSY); g.wait_for_timeout(800)
                if example: g.select_option("#example", label=example); g.wait_for_timeout(500); g.wait_for_function(BUSY); g.wait_for_timeout(1500)
                if then: g.locator(then).first.click(); g.wait_for_timeout(700); g.wait_for_function(BUSY); g.wait_for_timeout(2500)
                g.evaluate("(f) => { const t = document.querySelector('#time'); if (!t) return; t.step = 1; t.value = Math.round(t.max * f); t.dispatchEvent(new Event('input', { bubbles: true })); }", at); g.wait_for_timeout(1500)
                if more: g.locator(more).first.click(); g.wait_for_timeout(1500)
                g.mouse.move(2, 2); boxes = [x for x in (g.locator(s).first.bounding_box() for s in ("#stage", "#player") if g.locator(s).count()) if x]
                x0, y0 = min(v["x"] for v in boxes), min(v["y"] for v in boxes); x1, y1 = max(v["x"] + v["width"] for v in boxes), max(v["y"] + v["height"] for v in boxes)
                grab(g).crop([int(v) for v in (x0, y0, x1, y1)]).save(OUT / f"doc-{name}.png", optimize=True)
            except Exception as e: print("ERROR", name, str(e)[:300].replace("\n", " ~ "))
            c.close()
        net = "network.html?alone"
        take("bowl", "index.html?alone", "Local model of a step", at=0.03); take("swarm", "index.html?alone", "256 starts, four minima", at=0.12)
        take("split", net, "Variance of a small test set"); take("loss", net, "Two spirals", "label:has([name=show][value=space])"); take("network", net, "Two spirals"); take("wall", net, "16 random initializations"); take("folding", net, "Two spirals", "label:has([name=show][value=fold])", at=1.0)
        take("digits", "lab.html?page=digits&alone"); take("attention", "attention.html?alone", "Induction head"); take("flow", "lab.html?page=making&alone"); take("maze", "maze.html?alone", at=0.6)
    for one in (clip, phone, pictures, docs): step(one.__name__, one)
    b.close()
