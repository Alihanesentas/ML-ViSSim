"""Scratch: pictures of the sketch of the lab."""
import base64, csv, io, json, os, subprocess, sys, time, urllib.request
from pathlib import Path
from urllib.parse import quote
from PIL import Image
from playwright.sync_api import sync_playwright
root = Path(__file__).parents[1]
base = "http://127.0.0.1:5000/"
COLS = [f"x{i}" for i in range(1, 11)]
FRIEDMAN = json.load(open(root / ".github" / "friedman.json"))
INIT = "Storage.prototype.getItem = new Proxy(Storage.prototype.getItem, {apply: (t, s, a) => /tour|seen/i.test(a[0]) ? '1' : a[0] === 'theme' && window.__light ? 'light' : /folded/.test(a[0]) ? '1' : Reflect.apply(t, s, a)});"
def shot(page, name, full=False):
    im = Image.open(io.BytesIO(page.screenshot(full_page=full))).convert("RGB"); o = io.BytesIO(); im.save(o, "WEBP", quality=90); t = base64.b64encode(o.getvalue()).decode()
    for k in range(0, len(t), 20000): print("PART", name + ".webp", t[k:k + 20000])
def quiet(page): page.wait_for_function("!document.body.hasAttribute('aria-busy')", timeout=60000); page.wait_for_timeout(1500)
def opened(b, name, w=1440, h=900, light=False, plan=FRIEDMAN):
    phone = w < 500; page = b.new_page(viewport={"width": w, "height": h}, is_mobile=phone, has_touch=phone, device_scale_factor=1.5 if not phone else 2); page.set_default_timeout(60000)
    page.on("pageerror", lambda e: print("ERROR", name, e, (e.stack or "")[:500].replace("\n", " ~ "))); page.on("console", lambda m: print("CON", name, m.text[:300]) if m.type == "error" else None)
    page.add_init_script(("window.__light = true;" if light else "") + INIT); page.goto(base + "playground.html" + ("#" + quote(json.dumps(plan)) if plan else "")); page.wait_for_timeout(1500)
    quiet(page); print("NOTE", name, page.locator("#message").inner_text(), page.locator("#read").text_content()); return page

part = int(os.environ["PART"]); HEAVY = ['race', 'gan', 'diffusion', 'attention']; NAMES = [HEAVY[part % 10]] if part > 9 else json.load(open(root / '.github' / 'names.json'))[part::9]; some = [[n] for n in NAMES]
if len(sys.argv) < 2:
    server = subprocess.Popen([sys.executable, "app.py"], cwd=root / "backend", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); time.sleep(12)
    for k in range(len(some)):
        try: subprocess.run([sys.executable, __file__, str(k)], timeout=150)
        except subprocess.TimeoutExpired: print("ROW NOT", some[k][0], "took longer than 150 s", flush=True)
    server.terminate(); sys.exit()

MOVED = """() => { const [one] = desk.open, bar = one.bar.children[1], inside = document.querySelector('.screen iframe').contentDocument; bar.value = Math.floor(one.last / 2); bar.dispatchEvent(new Event('input')); const page = inside.getElementById('time'); return { last: one.last, there: Number(page.max), asked: Math.floor(one.last / 2), now: Number(page.value), says: one.said.textContent }; }"""
def small(page, name, k):
    im = Image.open(io.BytesIO(page.locator(".screen").first.screenshot())).convert("RGB"); im.thumbnail((480, 420)); o = io.BytesIO(); im.save(o, "WEBP", quality=80); t = base64.b64encode(o.getvalue()).decode()
    for i in range(0, len(t), 20000): print("PART", f"{k}-{name}.webp", t[i:i + 20000])
mac = sys.platform == "darwin"
with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome" if mac else None, headless=not mac, args=["--use-angle=metal", "--enable-gpu"] if mac else ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"]); page = opened(b, "pages", plan=json.loads('{"formula":"w0+w1*x1+w2*x2+w3*x3","loss":"(p-y)^2","weights":{},"steps":30,"walkers":[{"algorithm":"LBFGS","settings":{}}],"data":{"formula":"x1+x2","features":3},"screens":[]}'))
    name = some[int(sys.argv[1])][0]; begun = time.time()
    try:
        page.evaluate("(name) => { desk.layout = [[name, 2, 1, {}], ['data', 4, 1, {}], ['data', 6, 1, {}]]; }", name); 
        if part > 9:
            for _ in range(24):
                a = time.time(); s = page.evaluate("[desk.open[0].last ?? null, desk.open[0].said.textContent, document.querySelector('.screen iframe')?.contentDocument?.getElementById('message')?.textContent?.slice(0, 90), document.querySelector('.screen iframe')?.contentDocument?.getElementById('learning-text')?.textContent]"); print("NOTE wait", name, sys.platform, round(time.time() - begun, 1), "answer", round(time.time() - a, 2), s, flush=True)
                if s[0]: break
                page.wait_for_timeout(2500)
        page.wait_for_function("desk.open[0].last > 1", timeout=40000); took = time.time() - begun; page.wait_for_timeout(900); got = page.evaluate(MOVED); page.wait_for_timeout(700)
        print("ROW", "ok" if got["last"] == got["there"] and got["asked"] == got["now"] else "ODD", name, f"{took:.1f} s", json.dumps(got), flush=True); small(page, name, "s")
        if name in ("index", "tables", "clusters", "gan", "digits", "maze", *HEAVY):
            page.evaluate("(name) => { desk.layout = [[name, 4, 2, { beside: 'settings' }]]; }", name); page.wait_for_function("desk.open[0].last > 1", timeout=40000); page.wait_for_timeout(1500); small(page, name, "b"); print("NOTE beside", name)
    except Exception as e: print("ROW NOT", name, str(e)[:90].replace("\n", " "))
    b.close()
