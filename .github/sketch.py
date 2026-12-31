"""Scratch: pictures of the sketch of the lab."""
import base64, csv, io, json, os, subprocess, sys, time, urllib.request
from pathlib import Path
from urllib.parse import quote
from PIL import Image
from playwright.sync_api import sync_playwright
root = Path(__file__).parents[1]
server = subprocess.Popen([sys.executable, "app.py"], cwd=root / "backend", stdout=subprocess.DEVNULL, stderr=open("/tmp/err", "w"))
base = "http://127.0.0.1:5000/"
for _ in range(60):
    try: urllib.request.urlopen(base); break
    except OSError: time.sleep(0.5)
COLS = [f"x{i}" for i in range(1, 11)]
FRIEDMAN = {"formula": "h[i] = tanh(sum(j, 1, 10, a[i, j]*x[j]) + b[i])\nsum(i, 1, 6, v[i]*h[i]) + c", "loss": "(p - y)^2 / 2", "weights": {}, "l2": 0.0005,
            "walkers": [{"algorithm": "Adam", "settings": {"learning_rate": 0.05}}], "steps": 500, "mode": "build",
            "data": {"formula": "10 sin(pi x1 x2) + 20 (x3 - 0.5)^2 + 10 x4 + 5 x5", "columns": [{"name": c, "low": 0, "high": 1} for c in COLS], "rows": 500, "noise": 1, "seed": 0}}
INIT = "Storage.prototype.getItem = new Proxy(Storage.prototype.getItem, {apply: (t, s, a) => /tour|seen/i.test(a[0]) ? '1' : a[0] === 'theme' && window.__light ? 'light' : /folded/.test(a[0]) ? '1' : Reflect.apply(t, s, a)});"
def shot(page, name, full=False):
    im = Image.open(io.BytesIO(page.screenshot(full_page=full))).convert("RGB"); o = io.BytesIO(); im.save(o, "WEBP", quality=90); t = base64.b64encode(o.getvalue()).decode()
    for k in range(0, len(t), 20000): print("PART", name + ".webp", t[k:k + 20000])
def opened(b, name, w=1440, h=900, light=False, plan=FRIEDMAN):
    phone = w < 500; page = b.new_page(viewport={"width": w, "height": h}, is_mobile=phone, has_touch=phone, device_scale_factor=1.5 if not phone else 2)
    page.on("pageerror", lambda e: print("ERROR", name, e)); page.on("console", lambda m: print("CON", name, m.text[:300]) if m.type == "error" else None)
    page.add_init_script(("window.__light = true;" if light else "") + INIT); page.goto(base + "playground.html" + ("#" + quote(json.dumps(plan)) if plan else "")); page.wait_for_timeout(1500)
    page.wait_for_function("!document.body.hasAttribute('aria-busy')", timeout=60000); page.wait_for_timeout(1500); print("NOTE", name, page.locator("#message").inner_text(), page.locator("#read").text_content()); return page
def tested(page):
    page.evaluate("test(() => drawAll(['compare']))"); page.wait_for_timeout(300)
def at(page, k): page.locator("#time").evaluate("(e, k) => { e.value = k; e.dispatchEvent(new Event('input')); }", k); page.wait_for_timeout(500)
which = os.environ.get("WHICH", "made")
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
    if which == "made":
        page = opened(b, "made"); tested(page); shot(page, "made-end"); at(page, 60); shot(page, "made-60"); at(page, 500)
        s = page.locator(".profiles input").nth(0); s.evaluate("(e) => { e.value = 0.95; e.dispatchEvent(new Event('input')); }"); page.wait_for_timeout(200); shot(page, "made-drag"); s.evaluate("(e) => e.dispatchEvent(new Event('change'))")
        page.click("#plus"); page.wait_for_timeout(200); shot(page, "made-menu"); page.click("#menu button:text('Ants')"); page.wait_for_timeout(4000); shot(page, "made-ants")
        page.click("[data-kind=page] header button >> nth=1"); page.wait_for_timeout(300); page.click("[data-kind=features] header button >> nth=0" if page.locator("[data-kind=features] .more button:visible").count() == 0 else "[data-kind=features] [aria-label^=Enlarge]"); page.wait_for_timeout(700); shot(page, "made-large")
    if which == "table":
        from sklearn.datasets import load_diabetes
        d = load_diabetes(scaled=False)
        with open("/tmp/diabetes.csv", "w") as f:
            w = csv.writer(f); w.writerow([*d.feature_names, "target"]); w.writerows([[*map(lambda v: round(float(v), 5), x), y] for x, y in zip(d.data, d.target)])
        for light in (False, True):
            page = opened(b, "table", light=light, plan=None); page.locator("[name=source][value=table]").evaluate("(e) => e.click()"); page.set_input_files("#file", "/tmp/diabetes.csv"); page.wait_for_timeout(1500); page.wait_for_function("!document.body.hasAttribute('aria-busy')")
            page.evaluate("""() => { const s = page.state.plan; s.formula = "h[i] = tanh(a1[i]*age + a2[i]*sex + a3[i]*bmi + a4[i]*bp + a5[i]*s1 + a6[i]*s2 + a7[i]*s3 + a8[i]*s4 + a9[i]*s5 + a10[i]*s6 + b[i])\\nsum(i, 1, 3, v[i]*h[i]) * 60 + 150 + c"; s.weights = {}; s.walkers = [{algorithm: 'Adam', settings: {learning_rate: 0.02}}]; s.l2 = 1; s.steps = 400; }"""); page.fill("#formula", page.evaluate("page.state.plan.formula"), force=True) if False else None
            page.locator("#example").evaluate("(e) => 0"); page.evaluate("document.querySelector('#steps-control input[type=number]').dispatchEvent(new Event('change'))"); page.wait_for_timeout(1500); page.wait_for_function("!document.body.hasAttribute('aria-busy')", timeout=60000); page.wait_for_timeout(1000)
            tested(page); shot(page, "table-light" if light else "table")
            page.click("[data-kind=data] [aria-label^=Enlarge]"); page.wait_for_timeout(600); page.select_option("[aria-label=Map]", "umap") if light else None; page.wait_for_timeout(4000 if light else 300); shot(page, "table-large" + ("-light" if light else ""))
    if which == "phone":
        page = opened(b, "phone", 390, 844); tested(page); shot(page, "phone"); page.evaluate("scrollTo(0, 420)"); page.wait_for_timeout(600); shot(page, "phone-2"); shot(page, "phone-full", True)
        page = opened(b, "wide", 1920, 1080); tested(page); shot(page, "wide")
    b.close()
server.terminate(); t = open("/tmp/err").read(); print("NOTE server", t[-1500:].replace("\n", " ~ ") if "Traceback" in t else "ok")
