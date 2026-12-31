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
    phone = w < 500; page = b.new_page(viewport={"width": w, "height": h}, is_mobile=phone, has_touch=phone, device_scale_factor=1.5 if not phone else 2); page.set_default_timeout(12000); page.on("response", lambda r: print("CON", name, r.status, r.url, r.text()[:200], (r.request.post_data or "")[:200]) if r.status == 400 else None)
    page.on("pageerror", lambda e: print("ERROR", name, e, (e.stack or "")[:500].replace("\n", " ~ "))); page.on("console", lambda m: print("CON", name, m.text[:300]) if m.type == "error" and "404" not in m.text else None)
    page.add_init_script(("window.__light = true;" if light else "") + INIT + (f"if (!localStorage.getItem('lab-panels')) {OPEN};" if kind in ("wide", "drag", "show") else "") + "if (self === top && !localStorage.getItem('intro')) localStorage.setItem('intro', 'seen');"); page.goto(base + "playground.html" + ("#" + quote(json.dumps(plan)) if plan else "")); page.wait_for_timeout(1500)
    quiet(page); print("NOTE", name, page.locator("#message").inner_text(), page.locator("#read").text_content()); return page
def tested(page):
    page.locator(".begin").first.evaluate("(e) => e.click()"); page.wait_for_function("/test error/.test(document.querySelector('[data-screen=compare] .said').textContent)", timeout=60000); page.wait_for_timeout(300)
def at(page, k): page.locator("#time").evaluate("(e, k) => { e.value = k; e.dispatchEvent(new Event('input')); }", k); page.wait_for_timeout(500)
def step(name, act):
    try: act()
    except Exception as e: print("ERROR step", name, str(e)[:400].replace("\n", " ~ "))
def wait(page, js, ms=20000): page.wait_for_function(js, timeout=ms)

which = os.environ.get("WHICH", "wide")
from sklearn.datasets import load_diabetes
d = load_diabetes(scaled=False)
with open("/tmp/diabetes.csv", "w") as f:
    w = csv.writer(f); w.writerow([*d.feature_names, "target"]); w.writerows([[*map(lambda v: round(float(v), 5), x), y] for x, y in zip(d.data, d.target)])
OPEN = 'localStorage.setItem("lab-panels", JSON.stringify({left:{open:true,size:288},right:{open:true,size:292},bottom:{open:true,size:210}}))'
say = lambda name, *more: print("NOTE", name, *more)
def lay(page): return page.evaluate("JSON.stringify(desk.layout)")
def boxes(page): return page.evaluate("[...document.querySelectorAll('#screens > .screen')].map((n) => [n.dataset.screen, n.hidden, ...['offsetLeft','offsetTop','offsetWidth','offsetHeight'].map((k) => n[k])].join(' '))")
def drag(page, frm, to, name=None, grab=(40, 12)):
    frm.scroll_into_view_if_needed()
    a = frm.bounding_box(); page.mouse.move(a["x"] + grab[0], a["y"] + grab[1]); page.mouse.down(); page.mouse.move(a["x"] + grab[0] + 12, a["y"] + grab[1] + 9, steps=3); page.mouse.move(*to, steps=12); page.wait_for_timeout(250)
    if name: shot(page, name)
    page.mouse.up(); page.wait_for_timeout(600)
def spot(page, screen, u, v): r = page.locator(f"#screens [data-screen={screen}]").first.bounding_box(); return (r["x"] + u * r["width"], r["y"] + v * r["height"])
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
    light = which.endswith("-light"); tag = "-light" if light else ""; kind = which.replace("-light", "")
    if kind == "wide":
        page = opened(b, "wide", 1600, 940, light, plan=None); page.wait_for_timeout(2500); say("panels", page.evaluate("JSON.stringify(document.body.dataset)"), boxes(page)); shot(page, "all-open" + tag)
        def keys():
            page.locator("body").click(position={"x": 800, "y": 5}); page.evaluate("document.activeElement.blur()")
            for k in "123": page.keyboard.press(k)
            page.wait_for_timeout(700); say("folded", page.evaluate("JSON.stringify(document.body.dataset)")); shot(page, "all-folded" + tag)
            page.keyboard.press("0"); page.wait_for_timeout(700); shot(page, "all-away" + tag); page.click("#bring-back"); page.wait_for_timeout(200)
            for k in "123": page.keyboard.press(k)
            page.wait_for_timeout(500); say("open again", page.evaluate("JSON.stringify(document.body.dataset)"))
        step("keys", keys)
        def tabs():
            for t in ("Checks", "Problems", "History"): page.click(f"#below [role=tab]:has-text('{t}')"); page.wait_for_timeout(1200); shot(page, "below-" + t.lower() + tag); say(t, page.locator(f"#below [aria-label={t}][role=tabpanel]").inner_text()[:700].replace("\n", " | "))
        step("tabs", tabs)
        def log():
            page.click("#below [role=tab]:has-text('Log')"); page.locator(".log-row").nth(3).click(); page.wait_for_timeout(300); say("step", page.locator("#now").inner_text()); page.keyboard.press("ArrowDown"); page.wait_for_timeout(200); say("step", page.locator("#now").inner_text())
        step("log", log)
    if kind == "drag":
        page = opened(b, "drag", 1600, 940, light, plan=None); page.wait_for_timeout(1500); say("first", lay(page))
        def one():
            drag(page, page.locator("#shelf .good:has-text('Q-learning')").first if page.locator("#shelf [data-part=simulations]").evaluate("(e) => { document.querySelectorAll('#shelf details').forEach((d) => { d.open = true; }); return true; }") else None, spot(page, "maths", 0.5, 0.9), "landing" + tag) 
            page.wait_for_timeout(4000); say("dropped below", lay(page), boxes(page)); page.evaluate("document.querySelector('iframe').contentWindow.stays = 7")
            page.locator("#screens [data-screen=maze] header").wait_for(); drag(page, page.locator("#screens [data-screen=maze] header"), spot(page, "features", 0.5, 0.5), "landing-tab" + tag); say("as a tab", lay(page), "kept", page.evaluate("document.querySelector('iframe').contentWindow.stays")); page.wait_for_timeout(1200); shot(page, "tabs" + tag)
            drag(page, page.locator(".docktabs [role=tab]:has-text('Q-learning')"), spot(page, "training", 0.95, 0.5)); say("beside", lay(page), "kept", page.evaluate("document.querySelector('iframe').contentWindow.stays"))
            r = page.locator("#screens").bounding_box(); drag(page, page.locator("#screens [data-screen=maze] header"), (r["x"] + 4, r["y"] + 200)); say("at the edge of all", lay(page))
        step("one", one)
        def seam():
            s = page.locator(".seam.beside").first; q = s.bounding_box(); before = lay(page); page.mouse.move(q["x"] + 3, q["y"] + 60); page.mouse.down(); page.mouse.move(q["x"] + 90, q["y"] + 60, steps=6); page.mouse.up(); page.wait_for_timeout(300); say("line moved", before != lay(page), lay(page)); s.focus(); page.keyboard.press("ArrowLeft"); page.wait_for_timeout(200); say("with keys", lay(page), page.evaluate("document.activeElement.className"))
        step("seam", seam)
        def escape():
            a = page.locator("#screens [data-screen=maths] header").bounding_box(); before = lay(page); page.mouse.move(a["x"] + 40, a["y"] + 12); page.mouse.down(); page.mouse.move(700, 500, steps=8); page.keyboard.press("Escape"); page.mouse.up(); say("escaped", before == lay(page), page.locator(".carried").count())
        step("escape", escape)
        def keys():
            page.locator("#screens [data-screen=maths] header").focus(); page.keyboard.press("Alt+ArrowLeft"); page.wait_for_timeout(300); say("alt left", lay(page), page.evaluate("document.activeElement.tagName"))
            page.click("#plus"); page.keyboard.type("swarm"); page.wait_for_timeout(300); shot(page, "search" + tag); say("found", page.locator("#shelf .good:visible").all_inner_texts()); page.keyboard.press("Enter"); page.wait_for_timeout(3000); say("entered", lay(page))
            page.fill("#shelf [type=search]", ""); page.locator("#shelf .good:has-text('Loss')").first.dblclick(); page.wait_for_timeout(2500); say("layout", lay(page)); page.fill(".save input", "Mine"); page.click(".save button"); page.wait_for_timeout(200); say("kept", page.locator(".ours").all_inner_texts()); shot(page, "kept" + tag)
            page.locator("#screens [data-screen=loss] header").dblclick(); page.wait_for_timeout(500); shot(page, "enlarged" + tag); say("enlarged", boxes(page)); page.locator("#screens [data-screen=loss] header").dblclick()
        step("keys", keys)
        def edges():
            e = page.locator(".edge.at-right"); q = e.bounding_box(); page.mouse.move(q["x"] + 5, 400); page.mouse.down(); page.mouse.move(q["x"] - 150, 400, steps=5); page.mouse.up(); page.wait_for_timeout(300); say("wider", page.locator("#shelf").bounding_box()["width"]); q = e.bounding_box(); page.mouse.move(q["x"] + 5, 400); page.mouse.down(); page.mouse.move(1590, 400, steps=5); page.mouse.up(); page.wait_for_timeout(300); say("pulled away", page.evaluate("document.body.dataset.right"))
        step("edges", edges)
        def past():
            page.evaluate("page.state.plan.weights.c = 1.5"); page.locator("#weights input[type=number]").last.evaluate("(e) => { e.value = 2.5; e.dispatchEvent(new Event('change')); }"); page.wait_for_timeout(600); quiet(page); page.locator("#steps-control input").first.evaluate("(e) => { e.value = 100; e.dispatchEvent(new Event('input')); e.dispatchEvent(new Event('change')); }"); page.wait_for_timeout(600); quiet(page)
            page.evaluate("document.querySelector('#example').value = 2; document.querySelector('#example').dispatchEvent(new Event('change'))"); page.wait_for_timeout(1200); quiet(page); page.click("#below [role=tab]:has-text('History')"); page.wait_for_timeout(200); say("history", page.locator("#pane-history").inner_text().replace("\n", " | ")); shot(page, "history" + tag); page.locator("#pane-history .entry-row").last.click(); page.wait_for_timeout(1500); quiet(page); say("back", page.evaluate("page.state.plan.formula"), page.locator("#pane-history .now").inner_text().replace("\n", " | "))
        step("past", past)
    if kind == "old":
        old = FRIEDMAN | {"screens": [["groups", 3, 1, {"count": "4"}, "free"], ["data", 3, 1, {"map": "umap", "colour": "y"}], ["features", 6, 1, {}]]}
        page = opened(b, "old", 1440, 900, light, plan=old); say("old address", lay(page)); page.wait_for_timeout(3000); shot(page, "old" + tag)
        page.select_option("[data-screen=data] select[aria-label=Colour]", "off"); page.wait_for_timeout(500); shot(page, "old-off" + tag); page.reload(); page.wait_for_timeout(2500); quiet(page); say("after a reload", lay(page))
        page.select_option("#example", label="Damped oscillation"); page.wait_for_timeout(1500); quiet(page); page.wait_for_timeout(2500); say("law", lay(page)); shot(page, "law" + tag); page.select_option("#example", label="Physics-informed loss, twelve rows"); page.wait_for_timeout(1500); quiet(page); page.wait_for_timeout(2000); shot(page, "both" + tag)
        page.locator("#fold").click(); page.wait_for_timeout(500); shot(page, "unfolded" + tag)
    if kind == "phone":
        page = opened(b, "phone", 390, 844, light, plan=None); page.wait_for_timeout(2000); shot(page, "phone" + tag, True); page.tap("#plus"); page.wait_for_timeout(500); shot(page, "phone-shelf" + tag); page.locator("#shelf summary:has-text('Layouts')").wait_for(); page.locator("#shelf .good:has-text('Loss')").first.tap(); page.wait_for_timeout(1500); say("tapped", lay(page), page.evaluate("document.body.dataset.right"), page.evaluate("[document.documentElement.scrollWidth, innerWidth]"))
        page = opened(b, "middle", 1024, 768, light, plan=None); page.wait_for_timeout(1500); shot(page, "middle" + tag, True); page.click("#plus"); page.wait_for_timeout(500); shot(page, "middle-shelf" + tag)
    if kind == "show":
        page = opened(b, "show", 1600, 940, light, plan=None); page.wait_for_timeout(1500)
        def one(): page.set_input_files("#file", "/tmp/diabetes.csv"); page.wait_for_timeout(1500); quiet(page); page.evaluate("Object.assign(page.state.plan, { l2: 8, steps: 300, walkers: [{algorithm: 'Adam', settings: {learning_rate: 0.03}}] })"); page.locator("#formula").evaluate("(e) => { e.value = 'h[i] = tanh(a1[i]*age + a2[i]*sex + a3[i]*bmi + a4[i]*bp + a5[i]*s1 + a6[i]*s2 + a7[i]*s3 + a8[i]*s4 + a9[i]*s5 + a10[i]*s6 + b[i])\\n150 + 60*(sum(i, 1, 3, v[i]*h[i]) + c)'; e.dispatchEvent(new Event('change')); }"); page.wait_for_timeout(1500); quiet(page); page.wait_for_timeout(2500); page.locator("#pane-log .log-row").first.hover(); page.mouse.move(800, 5); page.evaluate("getSelection().removeAllRanges(); document.activeElement.blur()"); shot(page, "show-1" + tag)
        def two(): drag(page, page.locator("#shelf .good:has-text('Clusters')").first, spot(page, "features", 0.9, 0.5), "show-2" + tag); page.wait_for_timeout(1500); shot(page, "show-2b" + tag)
        def three():
            page.evaluate("document.activeElement.blur()"); [page.keyboard.press(k) for k in "123"]; page.wait_for_timeout(1200); shot(page, "show-3" + tag); page.keyboard.press("0"); page.wait_for_timeout(1000); shot(page, "show-3b" + tag); page.keyboard.press("0"); [page.keyboard.press(k) for k in "123"]
        def four():
            page.evaluate("document.querySelector('#example').value = 2; document.querySelector('#example').dispatchEvent(new Event('change'))"); page.wait_for_timeout(1500); quiet(page); page.locator("#steps-control input").first.evaluate("(e) => { e.value = 40; e.dispatchEvent(new Event('input')); e.dispatchEvent(new Event('change')); }"); page.wait_for_timeout(1000); quiet(page); page.click("#below [role=tab]:has-text('Problems')"); page.wait_for_timeout(2500); say("problems", page.locator("#pane-problems").inner_text()); shot(page, "show-4" + tag); page.click("#below [role=tab]:has-text('History')"); page.wait_for_timeout(300); shot(page, "show-4b" + tag)
        def five():
            n = page.evaluate("[...document.querySelectorAll('#example option')].find((o) => /spring|oscillator/i.test(o.textContent)).textContent"); say("law", n); page.select_option("#example", label=n); page.wait_for_timeout(1500); quiet(page); page.wait_for_timeout(2500); page.click("#below [role=tab]:has-text('Checks')"); page.wait_for_timeout(2500); page.locator("#screens [data-screen=equation] h2").click(); page.wait_for_timeout(500); shot(page, "show-5" + tag)
        for k, act in enumerate([one, two, three, four, five]): step(str(k + 1), act)
    if kind == "start":
        page = opened(b, "start", 1600, 940, light, plan=None); page.wait_for_timeout(1500); say("panels", page.evaluate("JSON.stringify(document.body.dataset)"), lay(page)); shot(page, "start" + tag); page.click("#plus"); page.wait_for_timeout(1500); shot(page, "start-library" + tag)
        page.locator("#setup .shut legend button").first.evaluate("(e) => e.click()"); page.wait_for_timeout(300); page.locator("#weights").scroll_into_view_if_needed(); page.evaluate("document.querySelector('#setup').scrollTop = 9999"); page.wait_for_timeout(300); shot(page, "start-weights" + tag)
        page.select_option("#example", "6"); page.wait_for_timeout(1500); quiet(page); page.wait_for_timeout(1500); shot(page, "start-example6" + tag); page.select_option("#example", "2"); page.wait_for_timeout(1500); quiet(page); page.wait_for_timeout(1500); shot(page, "start-example3" + tag); say("math", page.locator("[data-screen=maths]").inner_text()[:900].replace("\n", " | "))
        for w, h, n in ((390, 844, "phone"), (1024, 768, "middle")):
            page = opened(b, n, w, h, light, plan=None); page.wait_for_timeout(1500); shot(page, "start-" + n + tag, True); say(n, page.evaluate("[document.documentElement.scrollWidth, innerWidth]"))
    if kind == "data":
        import openpyxl, datetime
        page = opened(b, "data", 1600, 940, light, plan=None); page.wait_for_timeout(1000)
        def csvs(): page.set_input_files("#file", "/tmp/diabetes.csv"); page.wait_for_timeout(1500); quiet(page); page.wait_for_timeout(2500); say("csv", lay(page), page.locator("#file-note").inner_text(), page.evaluate("page.state.plan.formula")); shot(page, "data-csv" + tag)
        def edit():
            c = page.locator(".cells-row").nth(2).locator("span").nth(3); c.dblclick(); page.wait_for_timeout(200); page.keyboard.type("60"); page.keyboard.press("Enter"); page.wait_for_timeout(1500); quiet(page); say("edited", page.locator(".cells-row").nth(2).inner_text().replace("\n", " "), page.locator("[data-screen=table] .said").inner_text())
            say("head", page.locator(".cells-head").inner_text()[:300].replace("\n", " ")); page.evaluate("navigator.clipboard")
            with page.expect_download() as d: page.click("[data-screen=table] .text:has-text('CSV')")
            say("saved", open(d.value.path()).read()[:120].replace("\n", " / "))
        def reload():
            page.reload(); page.wait_for_timeout(2500); quiet(page); say("after a reload", lay(page), page.locator("#file-note").inner_text(), page.locator(".cells-row").nth(2).inner_text().replace("\n", " "))
        def xlsx():
            w = openpyxl.Workbook(); s = w.active; s.append(["Tarih", "Şehir", "Sıcaklık", "Nem", "Verim"])
            for i in range(60): s.append([datetime.date(2026, 1, 1) + datetime.timedelta(days=i), ["İzmir", "Manisa", "Uşak"][i % 3], None if i == 7 else round(12 + 0.2 * i, 1), 40 + (i * 7) % 30, round(2 + 0.05 * i + (i % 3), 2)])
            w.save("/tmp/verim.xlsx"); page.click("#below [role=tab]:has-text('Log')"); page.wait_for_timeout(200); page.keyboard.press("2"); page.set_input_files("#file", "/tmp/verim.xlsx"); page.wait_for_timeout(1500); quiet(page); page.wait_for_timeout(2000); say("xlsx", page.locator("#file-note").inner_text(), page.locator("#message").inner_text(), page.locator(".cells-head").inner_text().replace("\n", " ")); shot(page, "data-xlsx" + tag)
        def paste():
            page.evaluate("document.activeElement.blur()"); page.evaluate(r"""() => { const d = new DataTransfer(); d.setData('text/plain', 'boy\tkilo\n' + Array.from({length: 30}, (_, i) => `${150 + i}\t${(45 + i * 0.9 + Math.sin(i) * 3).toFixed(1).replace('.', ',')}`).join('\n')); document.body.dispatchEvent(new ClipboardEvent('paste', {clipboardData: d, bubbles: true, cancelable: true})); }"""); page.wait_for_timeout(1500); quiet(page); page.wait_for_timeout(2000); say("pasted", page.locator("#file-note").inner_text(), page.locator("#message").inner_text(), "troubles", page.evaluate("[...desk.troubles.values()].map((t) => t.text).join()")); shot(page, "data-paste" + tag)
        def draw():
            while page.locator("#screens > .screen:visible header [aria-label^=Close]").count(): page.locator("#screens > .screen:visible header [aria-label^=Close]").first.click(); page.wait_for_timeout(150)
            page.wait_for_timeout(400); shot(page, "data-empty" + tag); page.click("#start .ways button:has-text('Draw')"); page.wait_for_timeout(1200); r = page.locator(".drawing").bounding_box()
            page.mouse.move(r["x"] + 60, r["y"] + r["height"] * .7); page.mouse.down()
            for i in range(1, 60): page.mouse.move(r["x"] + 60 + i * (r["width"] - 120) / 60, r["y"] + r["height"] * (.5 + .25 * __import__("math").cos(i / 9)))
            page.mouse.up(); page.wait_for_timeout(1800); quiet(page); page.wait_for_timeout(1000); say("drawn", lay(page), page.evaluate("page.state.table?.kept?.length"), page.locator("#message").inner_text()); shot(page, "data-drawn" + tag)
            say("drawn fits", page.evaluate("[desk.board.step, desk.board.last, desk.board.model.costs.at(-1)].join()")); page.select_option("[data-screen=draw] select >> nth=0", "classes"); page.wait_for_timeout(500); page.click(".patterns button:has-text('moons')"); page.wait_for_timeout(1500); quiet(page); page.wait_for_timeout(1500); say("moons", page.evaluate("page.state.plan.formula")); shot(page, "data-moons" + tag); page.click("#plus"); page.wait_for_timeout(500); page.locator("#shelf .good:has-text('Math')").first.dblclick(); page.wait_for_timeout(300); page.locator("#shelf .good:has-text('Predictions')").first.dblclick(); page.wait_for_timeout(1500); shot(page, "data-moons2" + tag)
        def drop():
            page.evaluate(r"""() => { const d = new DataTransfer(); d.items.add(new File(['a;b;y\n' + Array.from({length: 40}, (_, i) => `${i};${(i * i) % 11};${i * 2 + (i * i) % 11}`).join('\n')], 'x.csv')); for (const t of ['dragenter', 'dragover']) document.body.dispatchEvent(new DragEvent(t, {dataTransfer: d, bubbles: true, cancelable: true})); window.__d = d; }"""); page.wait_for_timeout(300); shot(page, "data-drop" + tag); page.evaluate("document.body.dispatchEvent(new DragEvent('drop', {dataTransfer: window.__d, bubbles: true, cancelable: true}))"); page.wait_for_timeout(1500); quiet(page); say("dropped", page.locator("#file-note").inner_text(), page.locator("#drop-here").is_visible(), page.locator("#message").inner_text())
        for n, act in (("csv", csvs), ("edit", edit), ("reload", reload), ("xlsx", xlsx), ("paste", paste), ("drop", drop), ("draw", draw)): step(n, act)
    if kind == "only":
        def go(name, address, w=1440, h=900):
            page = b.new_page(viewport={"width": w, "height": h}, is_mobile=w < 500, has_touch=w < 500, device_scale_factor=1.5); page.on("pageerror", lambda e: print("ERROR", name, e, (e.stack or "")[:400].replace("\n", " ~ "))); page.set_default_timeout(12000); page.add_init_script(("window.__light = true;" if light else "") + INIT + "if (self === top) localStorage.setItem('intro', 'seen');"); page.goto(base + address); page.wait_for_timeout(3000); quiet(page); page.wait_for_timeout(3000); say(name, page.url[:120], page.evaluate("document.querySelector('.screen.full h2')?.textContent ?? 'none'"), page.evaluate("[document.documentElement.scrollWidth, innerWidth]")); shot(page, "only-" + name + tag); return page
        def one():
            page = go("race", "race.html?way=3"); f = page.frame_locator("iframe"); say("way", f.locator(".way").inner_text().replace("\n", " | ")); f.locator(".way .next").click(); page.wait_for_timeout(3000); say("next", page.evaluate("document.querySelector('.screen.full h2')?.textContent"), page.evaluate("document.querySelector('iframe').contentWindow.location.href")); page.click(".to-lab"); page.wait_for_timeout(1500); quiet(page); shot(page, "only-back" + tag); say("back", lay(page)[:400])
        def two():
            page = go("maze", "maze.html"); f = page.frame_locator("iframe"); f.locator("#example").select_option(index=2); page.wait_for_timeout(2500); inner = page.evaluate("document.querySelector('iframe').contentWindow.location.href"); say("kept", lay(page)[:300]); page2 = go("shared", inner[len(base):]); say("same", page2.evaluate("document.querySelector('iframe').contentWindow.location.href") == inner); page.reload(); page.wait_for_timeout(4000); quiet(page); say("reload", lay(page)[:200], page.evaluate("document.querySelector('iframe').contentWindow.location.href") == inner)
        def three():
            page = go("gallery", "simulations.html"); page.locator("a[href*='lab.html?page=digits']").first.click(); page.wait_for_timeout(5000); say("from the gallery", page.url[:90], page.evaluate("document.querySelector('.screen.full h2')?.textContent")); shot(page, "only-digits" + tag); page.go_back(); page.wait_for_timeout(1500); say("back button", page.url); go("cost", "index.html"); go("root", ""); go("alone", "gan.html?alone"); go("phone", "clusters.html", 390, 844); p = go("intro", "intro.html"); say("intro", p.locator(".last").inner_text().replace("\n", " | "))
        for n, act in (("one", one), ("two", two), ("three", three)): step(n, act)
    if kind == "small":
        page = opened(b, "small", 1600, 1000, light, plan=None); page.keyboard.press("0")
        def picture(name):
            r = page.locator(f"#screens [data-screen={name}] .body").first.bounding_box(); w = min(r["width"], r["height"] * 1.6); h = w / 1.6; left = r["x"] + ((r["width"] - w) / 2 if name in ("training", "data", "groups", "odd", "basins", "draw") else 0)
            im = Image.open(io.BytesIO(page.screenshot(clip={"x": left, "y": r["y"], "width": w, "height": h}))).convert("RGB").resize((400, 250), Image.LANCZOS); o = io.BytesIO(); im.save(o, "WEBP", quality=82); print("PART", "small-" + name + tag + ".webp", base64.b64encode(o.getvalue()).decode())
        def put(name, like=""): page.evaluate("(name) => { desk.layout = { row: [{ column: [name, 'loss'] , sizes: [560, 390] }, 'features'], sizes: [800, 740] }; }", name); page.wait_for_timeout(1500)
        for name in "features training loss maths predictions data groups compare checks ready finder odd basins".split():
            def one():
                put(name)
                if name == "compare": tested(page)
                elif name == "basins": page.locator("[data-screen=basins] .begin").click(); page.wait_for_function("/minim/.test(document.querySelector('[data-screen=basins] .said').textContent) && !/about/.test(document.querySelector('[data-screen=basins] .said').textContent)", timeout=200000); page.wait_for_timeout(800)
                else: page.wait_for_timeout(6000 if name in ("ready", "finder", "data", "groups", "odd") else 1500)
                if name == "maths": page.locator("[data-screen=features] h2").click(); page.wait_for_timeout(500)
                picture(name)
            if name != "basins": step(name, one)
        def basin(): page.keyboard.press("0"); page.select_option("#example", label="Damped oscillation"); page.wait_for_timeout(1500); quiet(page); page.keyboard.press("0"); one()
        def table(): page.set_input_files("#file", "/tmp/diabetes.csv"); page.wait_for_timeout(1500); quiet(page); put("table"); picture("table")
        def draw(): put("draw"); page.select_option("[data-screen=draw] select >> nth=0", "classes"); page.wait_for_timeout(400); page.click(".patterns button:has-text('moons')"); page.wait_for_timeout(1500); quiet(page); page.wait_for_timeout(1000); picture("draw")
        def law(): page.keyboard.press("0"); page.select_option("#example", label="Damped spring"); page.wait_for_timeout(1500); quiet(page); page.keyboard.press("0"); put("equation"); page.wait_for_timeout(800); picture("equation")
        for n, act in (("basins", basin), ("table", table), ("draw", draw), ("law", law)): step(n, act)
    b.close()
server.terminate(); t = open("/tmp/err").read(); print("NOTE server", t[-1500:].replace("\n", " ~ ") if "Traceback" in t else "ok")
