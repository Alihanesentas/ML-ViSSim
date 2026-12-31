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
def tested(page):
    page.locator(".begin").first.evaluate("(e) => e.click()"); page.wait_for_function("/error on new/.test(document.querySelector('[data-screen=compare] header p').textContent)", timeout=60000); page.wait_for_timeout(300)
def at(page, k): page.locator("#time").evaluate("(e, k) => { e.value = k; e.dispatchEvent(new Event('input')); }", k); page.wait_for_timeout(500)
def step(name, act):
    try: act()
    except Exception as e: print("ERROR step", name, str(e)[:400].replace("\n", " ~ "))
def wait(page, js, ms=20000): page.wait_for_function(js, timeout=ms)
def table(b, light):
    page = opened(b, "table", light=light, plan=None); page.locator("[name=source][value=table]").evaluate("(e) => e.click()"); page.set_input_files("#file", "/tmp/diabetes.csv"); page.wait_for_timeout(1500); quiet(page)
    page.evaluate("Object.assign(page.state.plan, { l2: 8, steps: 300, walkers: [{algorithm: 'Adam', settings: {learning_rate: 0.03}}] })")
    page.locator("#formula").evaluate("(e) => { e.value = 'h[i] = tanh(a1[i]*age + a2[i]*sex + a3[i]*bmi + a4[i]*bp + a5[i]*s1 + a6[i]*s2 + a7[i]*s3 + a8[i]*s4 + a9[i]*s5 + a10[i]*s6 + b[i])\\n150 + 60*(sum(i, 1, 3, v[i]*h[i]) + c)'; e.dispatchEvent(new Event('change')); }"); page.wait_for_timeout(1500); quiet(page); return page
def add(page, name): page.click("#plus"); page.click(f"#menu button:text-is('{name}')"); page.wait_for_timeout(400)
which = os.environ.get("WHICH", "made")
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
    if which == "made":
        page = opened(b, "made"); step("test", lambda: tested(page)); shot(page, "made-end"); at(page, 8); shot(page, "made-8")
        def turn():
            page.click("#step-in"); print("NOTE turn", page.locator("#weights").locator("xpath=..").inner_text()[:60].replace("\n", " "), page.evaluate("JSON.stringify(page.state.plan.turn.step)"))
            i = page.locator("#weights .weight input[type=number]").nth(1); print("NOTE weight", i.input_value()); i.fill("6"); i.press("Enter"); quiet(page); at(page, 40); shot(page, "turn"); print("NOTE costs", page.evaluate("JSON.stringify([page.state.result.before[0].cost.at(-1), page.state.result.runs[0].cost.at(-1), page.state.result.before[0].cost[7], page.state.result.runs[0].cost[7], page.state.result.runs[0].cost[8]])"))
            page.click("#step-in"); quiet(page); print("NOTE undone", page.evaluate("JSON.stringify([page.state.result.before.length, page.state.result.runs[0].cost.at(-1), page.state.plan.weights.a_1_1 ?? Object.values(page.state.plan.weights)[1]])"))
        step("turn", turn)
        def two():
            page.evaluate("desk.layout = [['features', 6, 1, {}], ['features', 6, 1, {}]]"); page.wait_for_timeout(500); at(page, 9999); page.locator("[data-screen=features] .link").nth(1).click(); page.locator(".own-bar input").nth(1).evaluate("(e) => { e.value = 6; e.dispatchEvent(new Event('input')); }"); page.wait_for_timeout(400); shot(page, "two-times")
            print("NOTE bars", page.locator(".own-bar output").nth(1).inner_text(), "|", page.locator("#now").inner_text()); page.locator(".own-bar button").nth(1).click(); page.wait_for_timeout(1500); print("NOTE own plays", page.locator(".own-bar output").nth(1).inner_text(), "| shared", page.locator("#now").inner_text()); page.locator("[data-screen=features] .link").nth(1).click(); print("NOTE linked again", page.evaluate("JSON.stringify(desk.layout)"))
        step("two", two)
        def drag():
            page.evaluate("desk.layout = [['features', 6, 2, {}]]"); page.wait_for_timeout(500); s = page.locator(".profiles input").nth(0); s.evaluate("(e) => { e.value = 0.98; e.dispatchEvent(new Event('input')); }"); page.wait_for_timeout(200); shot(page, "drag"); s.evaluate("(e) => e.dispatchEvent(new Event('change'))")
        step("drag", drag)
    if which == "table":
        from sklearn.datasets import load_diabetes
        d = load_diabetes(scaled=False)
        with open("/tmp/diabetes.csv", "w") as f:
            w = csv.writer(f); w.writerow([*d.feature_names, "target"]); w.writerows([[*map(lambda v: round(float(v), 5), x), y] for x, y in zip(d.data, d.target)])
        for light in (False, True):
            tail = "-light" if light else ""; page = table(b, light); print("NOTE", page.locator("#read").text_content()[:200]); step("test", lambda: tested(page)); shot(page, "table" + tail)
            def plus():
                page.click("#plus"); page.wait_for_timeout(300); shot(page, "menu" + tail); print("NOTE menu", page.locator("#menu").inner_text().replace("\n", " | ")); page.click("#plus")
                page.locator("[data-screen=compare] [aria-label^=Close]").click(); add(page, "Groups"); page.wait_for_timeout(1500); add(page, "Learning agent"); page.wait_for_timeout(5000)
                page.select_option("[data-screen=data] select[aria-label=Colour]", label="3 groups"); page.wait_for_timeout(500); shot(page, "three-kinds" + tail); print("NOTE layout", page.evaluate("JSON.stringify(desk.layout)"), page.locator("[data-screen=maze] .own-bar output").inner_text(), "groups:", page.locator("[data-screen=groups] header p").inner_text())
                page.locator("[data-screen=maze] .own-bar input").evaluate("(e) => { e.value = 5; e.dispatchEvent(new Event('input')); }"); page.wait_for_timeout(300); print("NOTE maze at", page.frame_locator("iframe").locator("#now").inner_text()); page.locator("[data-screen=maze] .link").click(); at(page, 12); print("NOTE maze linked", page.frame_locator("iframe").locator("#now").inner_text(), "| groups", page.locator("[data-screen=groups] header p").inner_text())
            step("plus", plus)
            def rows(): add(page, "The rows"); page.wait_for_timeout(6000); shot(page, "rows" + tail)
            step("rows", rows)
    if which == "phone":
        page = opened(b, "phone", 390, 844); shot(page, "phone"); page.evaluate("scrollTo(0, 560)"); page.wait_for_timeout(600); shot(page, "phone-2"); shot(page, "phone-full", True); print("NOTE wide", page.evaluate("[document.documentElement.scrollWidth, innerWidth]"))
        page = opened(b, "wide", 1920, 1080); step("test", lambda: tested(page)); shot(page, "wide")
        LINK = FRIEDMAN | {"screens": [["groups", 3, 1, {"count": "4"}, "free"], ["data", 3, 1, {"map": "umap", "colour": "y"}], ["features", 6, 1, {}]]}
        page = opened(b, "link", plan=LINK); print("NOTE link", page.evaluate("JSON.stringify(desk.layout)"))
        def pages():
            page.set_default_timeout(20000)
            for name, address in json.load(open(root / ".github" / "pages.json")):
                try:
                    page.evaluate("async ([name, address]) => { const { page: make } = await import('/js/screens/page.js'); const { SCREENS } = await import('/js/screens/index.js'); if (!SCREENS.some((s) => s.name === name)) SCREENS.push(make(name, name, address)); desk.layout = []; desk.add(name, { at: [4, 2] }); }", [name, address]); wait(page, "/ of ([2-9]|[1-9][0-9]+)$/.test(document.querySelector('.own-bar output').textContent)", 15000); print("NOTE page ok", name, page.locator(".own-bar output").inner_text())
                except Exception as e: print("NOTE page NOT", name, str(e)[:80].replace("\n", " "), page.locator(".own-bar output").inner_text())
        step("pages", pages)
    b.close()
server.terminate(); t = open("/tmp/err").read(); print("NOTE server", t[-1500:].replace("\n", " ~ ") if "Traceback" in t else "ok")
