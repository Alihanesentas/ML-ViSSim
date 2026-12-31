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
    phone = w < 500; page = b.new_page(viewport={"width": w, "height": h}, is_mobile=phone, has_touch=phone, device_scale_factor=1.5 if not phone else 2); page.set_default_timeout(12000)
    page.on("pageerror", lambda e: print("ERROR", name, e, (e.stack or "")[:500].replace("\n", " ~ "))); page.on("console", lambda m: print("CON", name, m.text[:300]) if m.type == "error" else None)
    page.add_init_script(("window.__light = true;" if light else "") + INIT); page.goto(base + "playground.html" + ("#" + quote(json.dumps(plan)) if plan else "")); page.wait_for_timeout(1500)
    quiet(page); print("NOTE", name, page.locator("#message").inner_text(), page.locator("#read").text_content()); return page

part = int(os.environ["PART"]); some = json.load(open(root / ".github" / "pages.json"))[part::8]
if len(sys.argv) < 2:
    server = subprocess.Popen([sys.executable, "app.py"], cwd=root / "backend", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); time.sleep(4)
    for k in range(len(some)):
        try: subprocess.run([sys.executable, __file__, str(k)], timeout=45)
        except subprocess.TimeoutExpired: print("ROW NOT", some[k][0], "took longer than 45 s", flush=True)
    server.terminate(); sys.exit()
JS = """async ([name, address]) => { const { page: make } = await import('/js/screens/page.js'); const { SCREENS } = await import('/js/screens/index.js'); if (!SCREENS.some((s) => s.name === name)) SCREENS.push(make(name, name, address)); desk.layout = []; desk.add(name, { at: [4, 2] }); }"""
MOVED = """() => { const [one] = desk.open, bar = one.bar.children[1], inside = document.querySelector('.screen iframe').contentDocument; bar.value = Math.floor(one.last / 2); bar.dispatchEvent(new Event('input')); const page = inside.getElementById('time'); return { last: one.last, there: Number(page.max), asked: Math.floor(one.last / 2), now: Number(page.value), words: inside.getElementById('now')?.textContent, stage: inside.getElementById('stage').clientHeight, height: inside.documentElement.clientHeight }; }"""
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"]); page = opened(b, "pages", plan=json.loads('{"formula":"w0+w1*x1+w2*x2+w3*x3","loss":"(p-y)^2","weights":{},"steps":30,"walkers":[{"algorithm":"LBFGS","settings":{}}],"data":{"formula":"x1+x2","features":3}}'))
    for name, address in [some[int(sys.argv[1])]]:
        try:
            page.evaluate(JS, [name, address]); page.wait_for_function("desk.open[0].last > 1", timeout=9000); page.wait_for_timeout(250); got = page.evaluate(MOVED)
            print("ROW", "ok" if got["last"] == got["there"] and got["asked"] == got["now"] and got["stage"] > got["height"] * 0.9 else "ODD", name, json.dumps(got))
        except Exception as e: print("ROW NOT", name, str(e)[:90].replace("\n", " "))
        if name in ("Ants find the way", "Whole network", "Learning agent"):
            shot(page, "page-" + name.split()[0]); page.evaluate("(name) => { desk.layout = [[name, 2, 1, {}], ['features', 4, 1, {}], ['data', 6, 1, {}]]; }", name); page.wait_for_timeout(5000); shot(page, "small-" + name.split()[0])
    b.close()
