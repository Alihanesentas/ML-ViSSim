"""Scratch: the lab in one hand. Real touches on a phone, and what each of them does."""
import base64, io, os, time, json
from PIL import Image
from playwright.sync_api import sync_playwright
S = os.environ["BASE"]; READY = "document.body && !document.body.hasAttribute('aria-busy') && window.desk?.board.model"; W, H = 412, 771
def shot(page, name):
    im = Image.open(io.BytesIO(page.screenshot())).convert("RGB"); im = im.resize((im.width * 2 // 3, im.height * 2 // 3)); o = io.BytesIO(); im.save(o, "WEBP", quality=82); t = base64.b64encode(o.getvalue()).decode()
    for k in range(0, len(t), 20000): print("PART", name + ".webp", t[k:k + 20000])
say = lambda *a: print("NOTE", *a)
STATE = """() => { const d = document.body.dataset, v = visualViewport, one = [...document.querySelectorAll('#screens .screen')].filter(e => !e.hidden && e.checkVisibility()); return JSON.stringify({open: ['left','right','bottom'].filter(n => d[n] === 'open').join(), seen: one.map(e => e.dataset.screen).join(), step: document.querySelector('#now').textContent, zoom: +v.scale.toFixed(2), scroll: [scrollX, scrollY, v.pageTop], held: JSON.stringify(desk.board.held)?.slice(0, 60), bar: document.querySelector('#bench').innerText.slice(0, 60).replaceAll('\\n', ' ')}) }"""
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"]); h = dict(p.devices["Pixel 7"]); h.pop("default_browser_type"); h.update(viewport={"width": W, "height": H}, screen={"width": 412, "height": 915})
    def fresh():
        c = b.new_context(**h); page = c.new_page(); page.set_default_timeout(12000); page.on("pageerror", lambda e: print("ERROR page", str(e)[:300])); page.goto(S + "playground.html"); page.wait_for_function(READY, timeout=40000); page.wait_for_timeout(1200); page.finger = c.new_cdp_session(page); return page
    def touch(page, kind, *pts): page.finger.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": [{"x": x, "y": y, "id": i} for i, (x, y) in enumerate(pts)]})
    def drag(page, a, d, steps=10, wait=16):
        touch(page, "touchStart", a)
        for k in range(1, steps + 1): touch(page, "touchMove", (a[0] + d[0] * k / steps, a[1] + d[1] * k / steps)); page.wait_for_timeout(wait)
        touch(page, "touchEnd"); page.wait_for_timeout(450)
    def tap(page, x, y): touch(page, "touchStart", (x, y)); page.wait_for_timeout(60); touch(page, "touchEnd"); page.wait_for_timeout(400)
    def pinch(page, x, y, f, t):
        touch(page, "touchStart", (x - f, y), (x + f, y))
        for k in range(1, 9): r = f + (t - f) * k / 8; touch(page, "touchMove", (x - r, y), (x + r, y)); page.wait_for_timeout(16)
        touch(page, "touchEnd"); page.wait_for_timeout(450)
    def mid(page, q, n=0): r = page.locator(q).nth(n).bounding_box(); return (r["x"] + r["width"] / 2, r["y"] + r["height"] / 2)
    def tapon(page, q, n=0): tap(page, *mid(page, q, n))
    now = lambda page, what: say(what, page.evaluate(STATE))
    def step(name, act):
        try: act()
        except Exception as e: print("ERROR", name, str(e)[:300].replace("\n", " ~ "))
    tab = lambda page, name: tapon(page, f".docktabs [role=tab]:text-is('{name}')")
    foot = lambda page, n: tapon(page, "#foot button", n)
    CAM = "desk.open.find(o => o.kind.name === 'training').screen.scene.cameras.space.position.toArray().map(v => +v.toFixed(2)).join()"
    def features():
        q = fresh(); now(q, "features: start"); drag(q, (300, 400), (-200, 5)); now(q, "swipe left over the charts"); drag(q, (150, 500), (4, -200)); now(q, "drag up over the charts"); tap(q, 130, 300); now(q, "tap on a chart"); drag(q, (200, 125), (-150, 3)); now(q, "swipe left on the head"); drag(q, (200, 70), (-120, 0)); now(q, "drag the names"); pinch(q, 206, 400, 40, 140); now(q, "pinch over the screen"); shot(q, "a-pinched")
        drag(q, (206, 200), (0, 350)); now(q, "pull down in the middle"); drag(q, (206, 20), (0, 350)); now(q, "pull down from the formula")
    def training():
        q = fresh(); tab(q, "Training"); q.wait_for_timeout(800); say("cam", q.evaluate(CAM)); drag(q, (200, 400), (90, 0)); say("cam across", q.evaluate(CAM)); drag(q, (200, 400), (0, 120)); say("cam down", q.evaluate(CAM)); pinch(q, 206, 400, 40, 120); say("cam pinch in", q.evaluate(CAM)); shot(q, "b-near"); pinch(q, 206, 400, 140, 30); pinch(q, 206, 400, 140, 30); say("cam pinch out", q.evaluate(CAM)); shot(q, "b-far"); now(q, "training after"); tap(q, 206, 300); tap(q, 206, 300); say("cam after two taps", q.evaluate(CAM)); shot(q, "b-taps")
        tapon(q, "#play"); q.wait_for_timeout(900); now(q, "playing"); drag(q, (200, 400), (60, 20)); now(q, "turned while it plays"); tapon(q, "#play"); r = q.locator("#time").bounding_box(); drag(q, (r["x"] + 200, r["y"] + 22), (-120, 3)); now(q, "drawn along the time"); drag(q, (r["x"] + 60, r["y"] + 22), (60, -90)); now(q, "drawn along the time, finger leaves it"); shot(q, "b-time")
        for _ in range(4): tapon(q, "#step")
        now(q, "four quick steps")
    def sheets():
        q = fresh()
        for n in range(3): foot(q, n); now(q, f"foot {n}")
        foot(q, 2); now(q, "foot 2 again"); foot(q, 0); tap(q, 200, 60); now(q, "tap beside the sheet"); foot(q, 0); drag(q, (206, 500), (0, -250)); say("settings scrolled", q.evaluate("document.querySelector('#setup').scrollTop")); drag(q, (206, 400), (0, 260)); say("settings back", q.evaluate("document.querySelector('#setup').scrollTop")); drag(q, (206, 400), (0, 260)); now(q, "pull the settings down from the middle, at the top"); shot(q, "c-settings")
        if "left" not in q.evaluate("document.body.dataset.left === 'open' ? 'left' : ''"): foot(q, 0)
        t = time.time(); q.select_option("#example", "7"); q.wait_for_timeout(200); shot(q, "c-while-busy"); q.wait_for_function(READY, timeout=60000); say("example 7", round(time.time() - t, 1)); q.wait_for_timeout(500); now(q, "after choosing an example"); shot(q, "c-example")
        q.keyboard.press("Escape"); q.wait_for_timeout(400); foot(q, 1); drag(q, (206, 600), (0, -380)); say("library scrolled", q.evaluate("document.querySelector('.goods').scrollTop")); drag(q, (206, 300), (0, 300)); say("library back", q.evaluate("document.querySelector('.goods').scrollTop")); now(q, "library"); foot(q, 2); drag(q, (206, 640), (0, -120)); say("log scrolled", q.evaluate("document.querySelector('.steps-table').scrollTop")); drag(q, (300, 600), (-200, 0)); say("log sideways", q.evaluate("document.querySelector('.steps-table').scrollLeft")); shot(q, "c-log"); tapon(q, ".log-row", 3); now(q, "tap on a row of the log")
    def simulation():
        q = fresh(); foot(q, 1); q.locator(".find input").fill("q-learning"); q.wait_for_timeout(500); tapon(q, ".good:visible"); q.wait_for_timeout(4500); now(q, "simulation"); shot(q, "d-simulation"); tab(q, "Math"); q.wait_for_timeout(900); now(q, "its math"); shot(q, "d-math"); tab(q, "Features"); q.wait_for_timeout(500); tab(q, "Math"); q.wait_for_timeout(600); now(q, "math after features"); tab(q, "Q-learning and SARSA"); drag(q, (200, 400), (90, 10)); shot(q, "d-turned"); tapon(q, "[data-screen=maze] .own-bar button"); q.wait_for_timeout(1200); now(q, "its own play"); shot(q, "d-play"); tapon(q, "[data-screen=maze] .own-bar button"); foot(q, 0); shot(q, "d-settings"); foot(q, 0); pinch(q, 206, 400, 40, 140); now(q, "pinch over a simulation")
        tapon(q, "[data-screen=maze] header [aria-label^=Enlarge]"); q.wait_for_timeout(1500); shot(q, "d-large"); drag(q, (200, 700), (0, -400)); say("large scrolled", q.locator("iframe").element_handle().content_frame().evaluate("scrollY")); shot(q, "d-large-2"); q.evaluate("history.back()"); q.wait_for_timeout(1500); say("after back", q.url[:60]); shot(q, "d-back"); q.set_viewport_size({"width": 800, "height": 312}); q.wait_for_timeout(900); shot(q, "d-side")
    def table():
        q = fresh(); from pathlib import Path; Path("/tmp/evler.csv").write_text("alan,oda,yas,fiyat\n" + "\n".join(f"{40 + 7 * k % 90},{1 + k % 4},{k * 13 % 50},{100 + 3 * (40 + 7 * k % 90) - k * 13 % 50}" for k in range(80))); q.set_input_files("#file", "/tmp/evler.csv"); q.wait_for_function("document.querySelector('#file-note').textContent.includes('80')", timeout=60000); q.wait_for_function(READY, timeout=60000); q.wait_for_timeout(1000); now(q, "table"); drag(q, (200, 500), (0, -200)); say("table scrolled", q.evaluate("[document.querySelector('.cells').scrollTop, document.querySelector('.cells').scrollLeft]")); drag(q, (300, 500), (-200, 0)); say("sideways", q.evaluate("[document.querySelector('.cells').scrollTop, document.querySelector('.cells').scrollLeft]")); tap(q, 200, 450); tap(q, 200, 450); q.wait_for_timeout(300); shot(q, "e-cell"); say("writing", q.evaluate("document.activeElement.outerHTML.slice(0, 120)"))
    def turned():
        q = fresh(); tab(q, "Training"); q.set_viewport_size({"width": 800, "height": 312}); q.wait_for_timeout(1500); shot(q, "f-side"); q.set_viewport_size({"width": W, "height": H}); q.wait_for_timeout(1500); shot(q, "f-back"); now(q, "turned and back")
        q.set_viewport_size({"width": W, "height": 715}); q.wait_for_timeout(600); shot(q, "f-lower"); q.set_viewport_size({"width": W, "height": H}); foot(q, 1); q.locator(".find input").tap(); q.set_viewport_size({"width": W, "height": 430}); q.wait_for_timeout(700); shot(q, "f-keyboard")
    def model():
        q = fresh(); tapon(q, "#small-formula"); q.wait_for_timeout(500); shot(q, "g-model"); say("focus", q.evaluate("document.activeElement.id"), q.evaluate("document.activeElement.getAttribute('inputmode')")); drag(q, (206, 600), (0, -300)); say("model scrolled", q.evaluate("document.querySelector('#bench').scrollTop")); shot(q, "g-model-2"); tapon(q, "#fold"); now(q, "model closed")
    def shelf():
        q = fresh(); foot(q, 1); shot(q, "s-top"); q.evaluate("document.querySelector('.goods').scrollTop = 720"); q.wait_for_timeout(700); shot(q, "s-mid"); q.evaluate("[...document.querySelectorAll('.goods summary')].find(e => e.textContent === 'Clustering').click()"); q.evaluate("document.querySelector('.goods [open] summary:not(#x)')"); q.evaluate("[...document.querySelectorAll('.goods summary')].find(e => e.textContent === 'Regression').scrollIntoView({block: 'start'})"); q.wait_for_timeout(900); shot(q, "s-jobs")
        c = b.new_context(viewport={"width": 1440, "height": 900}, color_scheme="dark"); q = c.new_page(); q.goto(S + "playground.html"); q.wait_for_function(READY, timeout=40000); q.locator("#plus").click(); q.wait_for_timeout(1500); shot(q, "s-desk"); q.evaluate("[...document.querySelectorAll('.goods summary')].find(e => e.textContent === 'Clustering').click()"); q.evaluate("[...document.querySelectorAll('.goods summary')].find(e => e.textContent === 'Regression').scrollIntoView({block: 'start'})"); q.wait_for_timeout(900); shot(q, "s-desk-jobs")
    def desk():
        for theme in ("dark", "light"):
            c = b.new_context(viewport={"width": 1440, "height": 900}, color_scheme=theme); q = c.new_page(); q.goto(S + "playground.html"); q.wait_for_function(READY, timeout=40000)
            if theme == "light": q.locator("#theme").click()
            q.evaluate("desk.add('maze')"); q.wait_for_timeout(5000); shot(q, "h-desk-" + theme); c.close()
    for one in {"1": (features, training), "2": (sheets, table), "3": (simulation, desk, shelf), "4": (table,)}[os.environ["PART"]]: step(one.__name__, one)
