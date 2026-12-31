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
    page.locator("#formula").evaluate("(e) => { e.value = 'h[i] = tanh(a1[i]*age + a2[i]*sex + a3[i]*bmi + a4[i]*bp + a5[i]*s1 + a6[i]*s2 + a7[i]*s3 + a8[i]*s4 + a9[i]*s5 + a10[i]*s6 + b[i])\\n150 + 60*(sum(i, 1, 3, v[i]*h[i]) + c)'; e.dispatchEvent(new Event('change')); }"); page.wait_for_timeout(1500); quiet(page); page.locator('#fold').click(); page.locator('#fold').click(); return page
def add(page, name): page.click("#plus"); page.click(f"#menu button:text-is('{name}')"); page.wait_for_timeout(400)
which = os.environ.get("WHICH", "made")
from sklearn.datasets import load_diabetes
d = load_diabetes(scaled=False)
with open("/tmp/diabetes.csv", "w") as f:
    w = csv.writer(f); w.writerow([*d.feature_names, "target"]); w.writerows([[*map(lambda v: round(float(v), 5), x), y] for x, y in zip(d.data, d.target)])
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
    if which.startswith("ways"):
        light = which == "ways-light"; page = opened(b, "ways", 1440, 900, light); tag = "light-" if light else ""
        math = lambda: page.evaluate("[...document.querySelectorAll('.maths > *')].map((n) => n.innerText.replace(/\\s+/g, ' '))")
        head = lambda one: page.locator(f"[data-screen={one}] header p").first.inner_text()
        def every(one, name, kinds, wait=2500):
            for kind in kinds:
                page.locator(f"[data-screen={one}] select").first.select_option(kind); page.wait_for_timeout(wait); page.locator(f"[data-screen={one}] h2").click(); page.wait_for_timeout(150)
                print("NOTE", name, one, kind, "|", head(one), "|", math()[:9])
        def ten():
            page.evaluate("desk.layout = [['ready', 4, 1], ['maths', 2, 1], ['groups', 2, 1], ['odd', 2, 1], ['data', 2, 1]]"); page.wait_for_timeout(3500)
            every("ready", "ten", ["forest", "boosting", "neighbours", "vectors", "network", "linear", "ridge", "polynomial", "guess", "tree"]); shot(page, tag + "ways-1")
            every("groups", "ten", ["mixture", "density", "joining", "means"], 1200); every("odd", "ten", ["local", "gaussian", "forest"], 1500); shot(page, tag + "ways-2")
        step("ten", ten)
        def found():
            page.evaluate("desk.layout = [['finder', 3, 2], ['maths', 3, 1], ['features', 3, 1]]"); page.wait_for_timeout(2000); print("NOTE finder", head("finder"), math()); shot(page, tag + "ways-3")
            page.locator("[data-screen=finder] button.text").click(); page.wait_for_timeout(1500); quiet(page); page.wait_for_timeout(2500); print("NOTE used", page.evaluate("[page.state.plan.formula, desk.board.model.ended]"), page.locator("#take-back").inner_text()); shot(page, tag + "ways-4")
        step("found", found)
        def classes():
            page.select_option("#example", label="Two classes, two columns"); page.wait_for_timeout(1500); quiet(page); page.wait_for_timeout(1500)
            page.evaluate("desk.layout = [['ready', 3, 1], ['predictions', 3, 1], ['checks', 3, 1], ['maths', 3, 1]]"); page.wait_for_timeout(3000)
            every("ready", "classes", ["forest", "boosting", "neighbours", "vectors", "network", "linear", "guess", "tree"], 2000); page.locator("[data-screen=predictions] h2").click(); page.wait_for_timeout(300); print("NOTE classes", head("predictions"), math(), page.locator(".checks").inner_text()); shot(page, tag + "ways-5")
        step("classes", classes)
    if which.startswith("both"):
        light = which == "both-light"; page = opened(b, "both", 1440, 900, light)
        math = lambda: page.evaluate("[...document.querySelectorAll('.maths > *')].map((n) => n.innerText.replace(/\\s+/g, ' '))")
        def both():
            page.select_option("#example", label="Few rows and a law in one cost"); page.wait_for_timeout(1500); quiet(page); page.wait_for_timeout(2500); print("NOTE both", page.evaluate("desk.board.model.ended.k"), math()); page.hover(".maths .term"); shot(page, "both-1")
            page.locator("[data-screen=loss] select[aria-label='What is shown']").select_option("pull"); page.wait_for_timeout(2500); shot(page, "both-2")
            page.locator(".maths .factor").nth(1).fill("0.001"); page.keyboard.press("Enter"); page.wait_for_timeout(1500); quiet(page); page.wait_for_timeout(2500); print("NOTE less", page.evaluate("[page.state.plan.loss, desk.board.model.ended.k]"), math()); shot(page, "both-3")
            page.hover(".maths .term:nth-child(3)"); page.locator(".maths .term:nth-child(3) .switch").click(); page.wait_for_timeout(1500); quiet(page); page.wait_for_timeout(2500); print("NOTE dropped", page.evaluate("[page.state.plan.loss, Object.keys(desk.board.model.ended).length, document.querySelector('#take-back').textContent]"), math()); shot(page, "both-4")
        step("both", both)
        def saddle():
            page.select_option("#example", label="A wave that dies away"); page.wait_for_timeout(1500); quiet(page); page.wait_for_timeout(1500)
            page.evaluate("desk.layout = [['basins', 3, 2], ['maths', 3, 2]]"); page.wait_for_timeout(800); page.click("[data-screen=basins] .begin")
            page.wait_for_function("/different ends|same answer/.test(document.querySelector('[data-screen=basins] header p').textContent)", timeout=170000); page.locator("[data-screen=basins] h2").click(); page.wait_for_timeout(300); print("NOTE basins", page.locator("[data-screen=basins] header p").inner_text(), math()); shot(page, "basins" + ("-light" if light else ""))
        step("basins", saddle)
    if which.startswith("bend"):
        light = which == "bend-light"; page = opened(b, "bend", 1440, 900, light)
        math = lambda: page.evaluate("[...document.querySelectorAll('.maths > *')].map((n) => n.innerText.replace(/\\s+/g, ' '))")
        def lens(tag, ks):
            page.evaluate("desk.layout = [['training', 3, 2, { lens: true }], ['maths', 3, 2]]"); page.wait_for_timeout(1500)
            page.locator("[data-screen=training] h2").click()
            for k in ks: at(page, k); page.wait_for_timeout(2500); print("NOTE bend", tag, k, page.locator("[data-screen=training] header p").inner_text(), math()); shot(page, f"bend-{tag}-{k}")
        step("many", lambda: lens("many", (3, 200)))
        def wave():
            page.select_option("#example", label="A wave that dies away"); page.wait_for_timeout(1500); quiet(page); page.wait_for_timeout(1500); lens("wave", (300,))
            page.evaluate("desk.layout = [['basins', 3, 2], ['maths', 3, 1], ['training', 3, 1]]"); page.wait_for_timeout(800); page.click("[data-screen=basins] .begin"); page.wait_for_timeout(9000); shot(page, "basins-rough"); print("NOTE rough", page.locator("[data-screen=basins] header p").inner_text())
            page.wait_for_function("/different ends|same answer/.test(document.querySelector('[data-screen=basins] header p').textContent)", timeout=170000); page.locator("[data-screen=basins] h2").click(); page.wait_for_timeout(300); print("NOTE basins", page.locator("[data-screen=basins] header p").inner_text(), math()); shot(page, "basins")
        step("wave", wave)
    if which.startswith("checks"):
        light = which == "checks-light"; page = opened(b, "checks", 1440, 900, light)
        said = lambda: page.evaluate("[...document.querySelectorAll('.checks section')].map((n) => n.innerText.replace(/\\s+/g, ' '))")
        def go(tag):
            page.evaluate("desk.layout = [['checks', 3, 2], ['maths', 3, 1], ['features', 3, 1]]"); page.wait_for_timeout(1500)
            for k in range(page.locator(".checks button:visible").count()): page.locator(".checks button:visible").first.click(); page.wait_for_timeout(200); page.wait_for_function("![...document.querySelectorAll('.checks section p')].some((p) => p.textContent === '…')", timeout=100000)
            print("NOTE", tag, page.locator("[data-screen=checks] header p").inner_text(), said()); shot(page, "checks-" + tag)
        step("friedman", lambda: go("friedman"))
        def law(): page.select_option("#example", label="A spring that comes to rest"); page.wait_for_timeout(1500); quiet(page); page.wait_for_timeout(2500); go("spring")
        step("spring", law)
        def growth(): page.select_option("#example", label="Growth to a limit"); page.wait_for_timeout(1500); quiet(page); page.wait_for_timeout(2500); go("growth")
        step("growth", growth)
    if which.startswith("law"):
        light = which == "law-light"; page = opened(b, "law", 1440, 900, light, plan=None); names = page.locator("#example option").all_inner_texts(); print("NOTE examples", names)
        math = lambda: page.evaluate("[...document.querySelectorAll('.maths > *')].map((n) => n.innerText.replace(/\\s+/g, ' '))")
        for want, tag in (("spring", "spring"), ("Heat in a rod", "heat"), ("Find the friction", "find")):
            def law():
                label = next(n for n in names if want.lower() in n.lower()); page.evaluate("page.state.plan.screens = null"); page.select_option("#example", label=label); page.wait_for_timeout(1500); quiet(page); page.wait_for_timeout(3000); print("NOTE", tag, page.locator("#message").inner_text(), page.evaluate("JSON.stringify(desk.layout.map((x) => x[0]))"), page.locator(".screen header p").all_inner_texts()); at(page, 40); shot(page, "law-" + tag)
                for name in ("equation", "loss"): page.locator(f"[data-screen={name}] h2").click(); page.wait_for_timeout(300); print("NOTE", name, math())
                page.select_option("[data-screen=loss] select", "pull"); page.wait_for_timeout(300); shot(page, "law-" + tag + "-loss")
                r = page.locator(".maths .term").nth(1); r.hover(); r.locator(".switch").click(); page.wait_for_timeout(600); quiet(page); page.wait_for_timeout(1500); print("NOTE without", page.locator("#take-back").inner_text(), math(), page.locator("#message").inner_text()); shot(page, "law-" + tag + "-without")
            step(tag, law)
    if which == "cost":
        page = opened(b, "cost"); page.click("#plus"); page.click("#menu button:text-is('The cost')"); page.wait_for_timeout(4000); page.locator("[data-screen=loss] h2").click(); at(page, 60)
        math = lambda: page.evaluate("[...document.querySelectorAll('.maths > *')].map((n) => n.innerText.replace(/\\s+/g, ' '))")
        print("NOTE cost", math(), page.evaluate("page.state.result.runs[0].cost[60]")); shot(page, "cost-1")
        def drop(): r = page.locator(".maths .term").nth(1); r.hover(); r.locator(".switch").click(); page.wait_for_timeout(600); quiet(page); page.wait_for_timeout(1500); print("NOTE dropped", math(), page.locator("#take-back").inner_text(), page.evaluate("page.state.plan.l2")); shot(page, "cost-2")
        step("drop", drop)
        def own():
            page.evaluate("(() => { const p = page.state.plan; page.takeBack(); })()"); page.wait_for_timeout(800); quiet(page); page.locator("#loss").evaluate("(e) => { e.value = 'log(cosh(p - y)) + 0.05*abs(v1) - 0.01*p'; e.dispatchEvent(new Event('change')); }"); page.wait_for_timeout(1500); quiet(page); page.wait_for_timeout(1000); print("NOTE own", page.locator("#problem").inner_text(), page.locator("#message").inner_text(), math(), page.locator("[data-screen=loss] header p").inner_text()); shot(page, "cost-3")
        step("own", own)
    if which.startswith("path"):
        page = table(b, which == "path-light"); say = lambda: page.evaluate("[document.querySelector('[data-screen=predictions] header p').textContent, page.state.plan.formula.split('\\n').at(-1), JSON.stringify(page.state.plan.off ?? {}), document.querySelector('#take-back').textContent, page.state.result.learned.length]")
        def one():
            page.evaluate("desk.layout = [['groups', 3, 1], ['maths', 3, 1], ['features', 4, 1], ['predictions', 2, 1]]"); page.wait_for_timeout(3500); print("NOTE begin", say()); shot(page, "path-1")
            page.click("[data-screen=groups] .more .text"); page.wait_for_timeout(500); quiet(page); page.wait_for_timeout(1500); print("NOTE groups in", say(), page.locator("#message").inner_text()); shot(page, "path-2")
            page.locator("[data-screen=features] h2").click(); page.wait_for_timeout(300); print("NOTE rows", page.evaluate("[...document.querySelectorAll('.maths > *')].map((n) => n.innerText.replace(/\\s+/g, ' '))"), "switches", page.locator(".maths .switch").count())
        step("one", one)
        def two():
            r = page.locator(".maths .term").nth(3); r.hover(); page.wait_for_timeout(200); shot(page, "path-3"); r.locator(".switch").click(); page.wait_for_timeout(500); quiet(page); page.wait_for_timeout(800); print("NOTE off", say(), page.locator("#message").inner_text()); shot(page, "path-4"); page.locator(".maths .off .switch").click(); page.wait_for_timeout(400); quiet(page); print("NOTE on again", say())
            page.click("#take-back"); page.wait_for_timeout(400); quiet(page); print("NOTE undone", say())
        step("two", two)
        def three():
            page.evaluate("desk.layout = [['compare', 3, 2], ['features', 3, 2]]"); page.evaluate("desk.acts.addGroups({ count: 3 })"); page.wait_for_timeout(500); quiet(page); tested(page); page.wait_for_timeout(500); shot(page, "path-5"); print("NOTE compared", page.locator("[data-screen=compare] header p").inner_text())
        step("three", three)
    if which.startswith("math"):
        light = which == "math-light"; page = opened(b, "math", 1440, 900, light); at(page, 60); shot(page, "math-all")
        rows = lambda: page.evaluate("[...document.querySelectorAll('.maths > *')].map((n) => n.innerText.replace(/\\s+/g, ' ')).slice(0, 14)")
        print("NOTE rows", rows())
        def term():
            page.locator(".maths button.of").nth(2).hover(); page.wait_for_timeout(300); shot(page, "math-term"); print("NOTE says", page.locator("[data-screen=features] header p").inner_text())
            page.locator(".maths button.of").nth(2).click(); page.wait_for_timeout(200); page.mouse.move(700, 300); page.locator(".profiles input").nth(2).hover(); page.wait_for_timeout(300); shot(page, "math-open"); print("NOTE lit", page.locator(".maths .lit").all_inner_texts())
            page.locator(".profiles input").nth(2).evaluate("(e) => { e.value = 0.05; e.dispatchEvent(new Event('input')); }"); page.wait_for_timeout(200); print("NOTE moved", rows()[:4])
        step("term", term)
        def data(): page.locator("[data-screen=data] h2").click(); page.wait_for_timeout(300); shot(page, "math-data"); print("NOTE data", rows())
        step("data", data)
        def pred(): page.locator("[data-screen=predictions] h2").click(); page.wait_for_timeout(300); shot(page, "math-pred"); print("NOTE pred", rows())
        step("pred", pred)
        def grp():
            page.click("#plus"); page.click("#menu button:text-is('The rows')"); page.wait_for_timeout(5000); page.locator("[data-screen=groups] h2").click(); page.wait_for_timeout(300); at(page, 5); print("NOTE groups", rows()); page.locator(".maths button.of").nth(1).hover(); page.wait_for_timeout(300); shot(page, "math-groups")
            page.locator("[data-screen=groups] canvas").hover(); page.wait_for_timeout(300); print("NOTE lit", page.locator(".maths .lit").all_inner_texts()); page.locator(".maths button.of").nth(0).click(); page.wait_for_timeout(200); shot(page, "math-groups-open")
        step("groups", grp)
        def maze(): page.click("#plus"); page.fill("#menu input", "learning agent"); page.press("#menu input", "Enter"); page.wait_for_timeout(5000); page.locator("[data-screen=maze] h2").click(); page.wait_for_timeout(300); print("NOTE maze", page.locator("[data-screen=maths] header p").inner_text())
        step("maze", maze)
        def play(): page.evaluate("desk.layout = [['features', 4, 1], ['maths', 2, 1], ['training', 6, 1]]"); page.wait_for_timeout(800); at(page, 0); page.click("#play"); page.wait_for_timeout(3000); print("NOTE playing", page.locator("[data-screen=maths] header p").inner_text())
        step("play", play)
    if which == "menu":
        for w, h, light in [(1440, 900, False), (1440, 900, True), (390, 844, False)]:
            tail = f"-{w}" + ("-light" if light else ""); page = opened(b, "menu", w, h, light); page.click("#plus"); page.wait_for_timeout(300); shot(page, "plus" + tail); print("NOTE entries", page.locator("#menu button").count())
            page.fill("#menu input", "swarm"); page.wait_for_timeout(200); shot(page, "plus-found" + tail); print("NOTE found", page.locator("#menu button:visible").all_inner_texts())
            page.press("#menu input", "Enter"); page.wait_for_timeout(4000); print("NOTE opened", page.evaluate("JSON.stringify(desk.layout.map((x) => x[0]))")); shot(page, "plus-opened" + tail)
    if which == "made":
        page = opened(b, "made"); step("test", lambda: tested(page)); shot(page, "made-end"); at(page, 60); shot(page, "made-60")
        def turn():
            page.click("#step-in"); print("NOTE turn", page.locator("#weights").locator("xpath=..").inner_text()[:60].replace("\n", " "), page.evaluate("JSON.stringify(page.state.plan.turn.step)"))
            i = page.locator("#weights .weight input[type=number]").nth(1); print("NOTE weight", i.input_value()); i.fill("6"); i.press("Enter"); quiet(page); at(page, 9999); shot(page, "turn"); print("NOTE costs", page.evaluate("JSON.stringify([page.state.result.before[0].cost.at(-1), page.state.result.runs[0].cost.at(-1), page.state.result.before[0].cost[7], page.state.result.runs[0].cost[7], page.state.result.runs[0].cost[8]])"))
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
    b.close()
server.terminate(); t = open("/tmp/err").read(); print("NOTE server", t[-1500:].replace("\n", " ~ ") if "Traceback" in t else "ok")
