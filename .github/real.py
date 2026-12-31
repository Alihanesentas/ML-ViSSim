"""Scratch: the page itself, tried out and photographed."""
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
from sklearn.datasets import load_diabetes
d = load_diabetes(scaled=False)
with open("/tmp/diabetes.csv", "w") as f:
    w = csv.writer(f); w.writerow([*d.feature_names, "target"]); w.writerows([[*map(lambda v: round(float(v), 5), x), y] for x, y in zip(d.data, d.target)])
WAVE = {"formula": "a * exp(-b * x) * sin(c * x + d)", "loss": "(p - y)^2 / 2", "weights": {"a": 1, "b": 0.1, "c": 1.7, "d": 0}, "walkers": [{"algorithm": "LBFGS", "settings": {}}], "steps": 100, "mode": "test",
        "data": {"formula": "2 exp(-0.3 x) sin(2 x + 0.5)", "columns": [{"name": "x", "low": 0, "high": 8}], "rows": 300, "noise": 0.12, "seed": 3}}
INIT = "Storage.prototype.getItem = new Proxy(Storage.prototype.getItem, {apply: (t, s, a) => /tour|seen/i.test(a[0]) ? '1' : a[0] === 'theme' && window.__light ? 'light' : Reflect.apply(t, s, a)});"
def shot(page, name, full=False):
    im = Image.open(io.BytesIO(page.screenshot(full_page=full))).convert("RGB"); o = io.BytesIO(); im.save(o, "WEBP", quality=85); t = base64.b64encode(o.getvalue()).decode()
    for k in range(0, len(t), 20000): print("PART", name + ".webp", t[k:k + 20000])
def opened(b, name, w=1440, h=900, light=False, url="playground.html", plan=WAVE):
    phone = w < 500; page = b.new_page(viewport={"width": w, "height": h}, is_mobile=phone, has_touch=phone, device_scale_factor=1.4 if not phone else 2)
    page.on("pageerror", lambda e: print("ERROR", name, e)); page.on("console", lambda m: print("CON", name, m.text[:300]) if m.type == "error" else None)
    page.add_init_script(("window.__light = true;" if light else "") + INIT); page.goto(base + url + ("#" + quote(json.dumps(plan)) if plan else "")); page.wait_for_timeout(1500)
    page.wait_for_function("!document.body.hasAttribute('aria-busy')"); return page
def tested(page, name):
    page.wait_for_selector("#run-test:not([disabled])"); print("NOTE", name, page.locator("#test-plan").inner_text()); t = time.time(); page.click("#run-test")
    page.wait_for_function("document.querySelector('#run-test').textContent === 'Run it again'", timeout=60000); print("NOTE", name, "signs missing", page.evaluate("import('/js/core/help.js').then((help) => help.missing())"), "took", round(time.time() - t, 1), page.locator("#verdict").inner_text(), "|", page.locator("#test-notes").inner_text().replace("\n", " / "), "|", page.locator("#message").inner_text())
    for bad in page.evaluate("[...document.querySelectorAll('#setup,#test-facts,#test-stage,#test-record [role=tabpanel]')].filter(e=>e.checkVisibility()&&e.scrollHeight>e.clientHeight+2).map(e=>e.id+' '+e.scrollHeight+'>'+e.clientHeight)"): print("CHECK", name, bad)
which = os.environ.get("WHICH", "wave")
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
    if which == "wave":
        page = opened(b, "wave"); shot(page, "wave-before"); page.click("#run-test"); page.wait_for_function("/Split [3-9]/.test(document.querySelector('#test-plan').textContent)"); shot(page, "wave-during"); page.click("#run-test"); page.wait_for_timeout(300); print("NOTE stopped", page.locator("#verdict").inner_text(), page.locator("#run-test").inner_text())
        tested(page, "wave"); shot(page, "wave")
        def watch(name):
            page.click("[name=view][value=watch] + span"); page.wait_for_function("document.querySelector('#watch-rival .sums').textContent && !/once more/.test(document.querySelector('#watch-own .at').textContent)", timeout=40000); page.wait_for_timeout(300); shot(page, name + "-end"); print("NOTE", name, page.locator("#watched").inner_text().replace("\n", " / ")[:400], "| why:", page.locator("#why").inner_text())
            page.locator("#watch-time").evaluate("(e) => { e.value = 12; e.dispatchEvent(new Event('input')); }"); page.wait_for_timeout(200); shot(page, name + "-mid"); page.click("#watch-play"); page.wait_for_timeout(1000); print("NOTE plays", page.locator("#watch-time").input_value(), page.locator("#watch-play").inner_text())
            print("NOTE signs", page.evaluate("import('/js/core/help.js').then((help) => help.missing())")); page.click("[name=view][value=errors] + span")
        watch("watch"); page.click("[data-model=boosting]"); watch("watch-boosting")
        for tab in ("places", "missed", "all"): page.click(f"#tab-{tab}"); page.wait_for_timeout(300); shot(page, f"wave-{tab}")
        page.click("[name=mode][value=build] + span"); page.wait_for_timeout(800); shot(page, "wave-build"); page.click("[name=mode][value=test] + span"); page.wait_for_timeout(500); print("NOTE back", page.locator("#verdict").inner_text())
    if which == "people":
        page = opened(b, "people", 1440, 960, light=True, plan=None); page.set_input_files("#file", "/tmp/diabetes.csv") if page.locator("[name=source][value=table] + span").click() is None else None; page.wait_for_timeout(1500); page.wait_for_function("!document.body.hasAttribute('aria-busy')")
        page.click("[name=mode][value=test] + span"); tested(page, "people"); shot(page, "people")
        page.click("[data-model=network]"); print("NOTE why", page.locator("#why").inner_text()); page.click("[name=view][value=watch] + span"); page.wait_for_function("document.querySelector('#watch-rival .sums').textContent", timeout=40000); page.wait_for_timeout(500); shot(page, "people-watch"); page.click("[name=view][value=errors] + span")
        page.click("[name=mode][value=build] + span"); page.click("[name=writing][value=text] + span"); page.fill("#formula", "w0 + w1*bmi + w2*bp + w3*s5 + w4*sex + w5*s3 + w6*bmi*bp"); page.press("#formula", "Enter")
        page.click("[name=mode][value=test] + span"); page.on("request", lambda r: print("NOTE req", round(time.time() % 1000, 1), r.url[-14:], (r.post_data or "")[-60:]))
        try: tested(page, "people2")
        except Exception as e: print("NOTE stuck", page.locator("#run-test").inner_text(), page.locator("#test-plan").inner_text(), page.locator("#verdict").inner_text(), "|", page.locator("#message").inner_text())
        shot(page, "people2")
        page.click("#test-notes button"); page.wait_for_timeout(300); tested(page, "people3"); shot(page, "people3"); print("NOTE why", page.locator("#why").inner_text())
    if which == "phone":
        page = opened(b, "phone", 390, 844); tested(page, "phone"); shot(page, "phone", True); page.tap("[name=view][value=watch] + span"); page.wait_for_function("document.querySelector('#watch-rival .sums').textContent", timeout=40000); page.wait_for_timeout(500); shot(page, "phone-watch", True)
        TWO = {"formula": "w0 + w1*x1 + w2*x2", "loss": "softplus(p) - y*p + 0.01 * (w1^2 + w2^2)", "weights": {"w0": 0, "w1": 0, "w2": 0}, "walkers": [{"algorithm": "Newton", "settings": {}}], "steps": 50, "mode": "test", "data": {"formula": "max(0, sign(x1 + x2 - 0.5 + 0.4*x1*x2))", "features": 2, "noise": 0}}
        page = opened(b, "classes", plan=TWO); tested(page, "classes"); shot(page, "classes")
        page = opened(b, "tablet", 900, 1100); tested(page, "tablet"); shot(page, "tablet", True)
    b.close()
server.terminate(); print("NOTE server", open("/tmp/err").read()[-1500:].replace("\n", " ~ ") if "Traceback" in open("/tmp/err").read() else "ok")
