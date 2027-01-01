"""Scratch: the united cost in the lab."""
import base64, io, os, json
from PIL import Image
from playwright.sync_api import sync_playwright
S = os.environ["BASE"]; READY = "document.body && !document.body.hasAttribute('aria-busy') && window.desk?.board.model"
def shot(page, name, clip=None):
    im = Image.open(io.BytesIO(page.screenshot(clip=clip) if clip else page.screenshot())).convert("RGB"); o = io.BytesIO(); im.save(o, "WEBP", quality=84); t = base64.b64encode(o.getvalue()).decode()
    for k in range(0, len(t), 20000): print("PART", name + ".webp", t[k:k + 20000])
say = lambda *a: print("NOTE", *a)
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
    def fresh(ask="", **h):
        c = b.new_context(**(h or dict(viewport={"width": 1440, "height": 900}))); q = c.new_page(); q.set_default_timeout(15000); q.on("pageerror", lambda e: print("ERROR page", str(e)[:400])); q.on("console", lambda m: m.type == "error" and print("CON", m.text[:300])); q.goto(S + "playground.html" + ask); q.wait_for_function(READY, timeout=40000); q.wait_for_timeout(1000); return q
    def settle(q): q.wait_for_timeout(800); q.wait_for_function(READY, timeout=60000); q.wait_for_timeout(700)
    def state(q, what): say(what, q.evaluate("() => JSON.stringify({bar: document.querySelector('#small-formula').innerText.replace(/\\s+/g,' ').slice(0,400), problem: document.querySelector('#problem').textContent, message: document.querySelector('#message')?.textContent, goal: document.querySelector('[name=goal]:checked')?.value, loss: document.querySelector('#losses').value, eqs: [...document.querySelectorAll('.equation input[type=text]')].map(e => e.value), names: desk.board.model.equation?.names, data: desk.board.model.equation?.data, solves: !desk.board.target, cost: desk.board.model.costs.at(-1), parts: desk.board.model.run.parts?.map(p => p.at(-1))})"))
    def run(name, act):
        try: act()
        except Exception as e: print("ERROR", name, str(e)[:600].replace("\n", " ~ "))
    def mixed():
        q = fresh("?example=1"); state(q, "sine"); shot(q, "1-sine"); say("kind", q.locator("#kind").inner_text())
        q.click("#fold"); q.wait_for_timeout(300); shot(q, "2-open")
        q.fill("#new-equation", "u'' = -k u"); q.click("#add-equation"); settle(q); state(q, "with u'' = -k u"); shot(q, "3-mixed-open")
        q.fill("#new-equation", "u(0) = 0"); q.press("#new-equation", "Enter"); settle(q); state(q, "with u(0) = 0")
        q.evaluate("desk.add('loss')"); settle(q); q.click("#fold"); settle(q); shot(q, "4-mixed-loss")
        q.click("#fold"); q.select_option("#losses", "none"); settle(q); state(q, "no data term"); shot(q, "6-only")
        q.select_option("#losses", index=2); settle(q); state(q, "data term again")
        q.fill("#new-equation", "y' = -y"); q.click("#add-equation"); settle_error(q); state(q, "wrong"); shot(q, "7-wrong")
        q.reload(); q.wait_for_timeout(2500); state(q, "after a reload")
        for i in (3, 6, 13):
            q.select_option("#example", str(i)); settle(q); say("kind", i, q.locator("#kind").inner_text())
        q.click("#fold"); settle(q); shot(q, "8-kind"); q.locator("#take-back").click(); settle(q); state(q, "undo the example")
    def settle_error(q): q.wait_for_timeout(2500)
    def law():
        q = fresh(); q.select_option("#example", label="Damped spring"); settle(q); settle(q); state(q, "law"); shot(q, "8-law"); q.click("#fold"); settle(q); shot(q, "9-law-open")
    def training():
        q = fresh(); q.evaluate("document.querySelectorAll('#setup details, #setup .part').forEach(d => d.open = true)"); q.wait_for_timeout(300)
        say("controls", q.evaluate("[...document.querySelectorAll('#training-controls [data-name], #spread [data-name]')].map(e => e.dataset.name + ': ' + e.innerText.replace(/\\s+/g, ' ')).join(' | ')"))
        q.evaluate("document.querySelector('#training-controls').scrollIntoView({block: 'end'})"); shot(q, "a-training")
        for how in ("xavier", "he", "normal", "uniform"):
            q.locator("[data-name=draws] select, select[data-name=draws]").first.select_option(how, force=True); q.evaluate("document.querySelector('#shuffle').click()"); settle(q); say(how, q.evaluate("JSON.stringify([...document.querySelectorAll('#weights input[type=number]')].map(e => e.value))"))
        q.evaluate("document.querySelector('#spread').scrollIntoView({block: 'center'})"); shot(q, "b-start")
    def phone():
        h = dict(p.devices["Pixel 7"]); h.pop("default_browser_type"); q = fresh("?example=1", **h); state(q, "phone"); shot(q, "c-phone")
    PAGES = ["curves", "twice", "formula", "clusters", "nearness", "unusual", "making", "diffusion", "gan", "borders", "network", "asking", "flow", "dimensions", "forecast", "law"]
    TOLD = "(name) => { const one = desk.open.find(o => o.kind.name === name); const f = one.host.querySelector('iframe'); const d = f?.contentDocument; return JSON.stringify({said: one.said.textContent.slice(0, 160), without: one.host.classList.contains('without'), now: d?.getElementById('now')?.textContent.slice(0, 60), busy: d?.body.hasAttribute('aria-busy'), message: d?.querySelector('#message')?.textContent}) }"
    def pages(names, example, more=None):
        q = fresh(example); more and more(q)
        for name in names:
            posts = []; q.on("request", lambda r: r.method == "POST" and posts.append((r.url.split("/")[-1], '"own"' in (r.post_data or ""))))
            one = lambda: (q.evaluate("(name) => { desk.layout = name; }", name), q.wait_for_timeout(2500), q.wait_for_function("() => { const f = document.querySelector('iframe'); return !f || (f.contentDocument?.body && !f.contentDocument.body.hasAttribute('aria-busy')) }", timeout=45000), q.wait_for_timeout(1200))
            try:
                one(); say(name, q.evaluate(TOLD, name), sorted(set(posts))); shot(q, f"p-{name}{'-2' if more else ''}", {"x": 288, "y": 0, "width": 1112, "height": 870})
                posts.clear(); q.evaluate("page.state.plan.data.seed++; page.acts.dropLoss({})"); settle(q); q.wait_for_timeout(1500); say(name, "after other data", sorted(set(posts)))
            except Exception as e: print("ERROR", name, str(e)[:300].replace("\n", " ~ "))
    def classes(q):
        q.select_option("#example", label="Logistic regression"); settle(q)
    def motion(q):
        rows = "time,x,v\\n" + "\\n".join(f"{t/20:.2f},{__import__('math').exp(-t/60)*__import__('math').cos(t/10):.5f},{-__import__('math').exp(-t/60)*__import__('math').sin(t/10):.5f}" for t in range(200))
        q.evaluate(f"page.takeText('{rows}')"); settle(q); state(q, "own table"); 
        q.select_option("#example", "1"); settle(q); state(q, "sine on two columns"); q.select_option("#example", label="Linear regression with three columns"); settle(q); state(q, "three columns on two"); 
    def turned():
        q = fresh(); q.evaluate("addEventListener('error', (e) => console.error('STACK ' + e.error?.stack))"); q.evaluate("addEventListener('unhandledrejection', (e) => console.error('STACK ' + e.reason?.stack))")
        for i in range(22):
            q.select_option("#example", str(i)); settle(q); q.wait_for_timeout(600)
            say("example", i, q.evaluate("JSON.stringify({bar: document.querySelector('#kind').textContent.slice(0, 90), problem: document.querySelector('#problem').textContent, message: document.querySelector('#message')?.textContent, without: desk.open.filter(o => o.host.classList.contains('without')).map(o => o.kind.name + ': ' + o.said.textContent), screens: desk.open.map(o => o.kind.name).join()})"))
            if i in (1, 7, 14): shot(q, f"e-{i}")
    def own():
        for name in ("maze.html", "index.html", "physics.html", "lab.html?page=ants"):
            q = b.new_page(viewport={"width": 1440, "height": 900}); q.goto(S + name); q.wait_for_timeout(1500); q.wait_for_function("!document.body.hasAttribute('aria-busy')", timeout=60000); q.locator("#math-beside > summary").click(); q.wait_for_timeout(1500); q.locator("#math-beside").scroll_into_view_if_needed(); shot(q, "o-" + name.split(".")[0] + ("-2" if "?" in name else "")); q.close()
    def final():
        q = fresh(); q.evaluate("desk.layout = 'compare'"); q.wait_for_timeout(800); q.click(".begin:visible"); q.wait_for_function("!document.querySelector('.begin.last').hidden", timeout=90000); shot(q, "d-compare"); q.click(".begin.last"); q.wait_for_timeout(5000); say("final", q.evaluate("desk.open[1]?.said.textContent ?? ''"), q.evaluate("desk.open.map(o => o.said.textContent).join(' | ')")); shot(q, "d-final")
        q.evaluate("desk.layout = 'checks'"); q.select_option("#example", label="Linear regression with three columns"); settle(q); q.wait_for_timeout(2500); shot(q, "d-checks")
    {"1": lambda: run("mixed", mixed), "2": lambda: (run("law", law), run("training", training), run("phone", phone), run("final", final), run("turned", turned), run("own", own)),
     "3": lambda: run("plane", lambda: pages(PAGES[:9], "?example=1")), "4": lambda: (run("classes", lambda: pages(PAGES[9:13], "", classes)), run("many", lambda: pages(["dimensions"], "")), run("series", lambda: pages(["forecast", "law", "maze"], "", motion)))}[os.environ["PART"]]()
