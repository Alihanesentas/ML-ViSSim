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
    def fresh(**h):
        c = b.new_context(**(h or dict(viewport={"width": 1440, "height": 900}))); q = c.new_page(); q.set_default_timeout(15000); q.on("pageerror", lambda e: print("ERROR page", str(e)[:400])); q.on("console", lambda m: m.type == "error" and print("CON", m.text[:300])); q.goto(S + "playground.html"); q.wait_for_function(READY, timeout=40000); q.wait_for_timeout(1000); return q
    def settle(q): q.wait_for_timeout(800); q.wait_for_function(READY, timeout=60000); q.wait_for_timeout(700)
    def state(q, what): say(what, q.evaluate("() => JSON.stringify({bar: document.querySelector('#small-formula').innerText.replace(/\\s+/g,' ').slice(0,400), problem: document.querySelector('#problem').textContent, message: document.querySelector('#message')?.textContent, goal: document.querySelector('[name=goal]:checked')?.value, loss: document.querySelector('#losses').value, eqs: [...document.querySelectorAll('.equation input[type=text]')].map(e => e.value), names: desk.board.model.equation?.names, data: desk.board.model.equation?.data, solves: !desk.board.target, cost: desk.board.model.costs.at(-1), parts: desk.board.model.run.parts?.map(p => p.at(-1))})"))
    def run(name, act):
        try: act()
        except Exception as e: print("ERROR", name, str(e)[:600].replace("\n", " ~ "))
    def mixed():
        q = fresh(); state(q, "start"); shot(q, "1-start")
        q.click("#fold"); q.wait_for_timeout(300); shot(q, "2-open")
        q.fill("#new-equation", "u'' = -u"); q.click("#add-equation"); settle(q); state(q, "with u'' = -u"); shot(q, "3-mixed-open")
        q.fill("#new-equation", "u(0) = 0"); q.press("#new-equation", "Enter"); settle(q); state(q, "with u(0) = 0")
        q.click("#fold"); settle(q); shot(q, "4-mixed")
        q.locator(".docktabs [role=tab]", has_text="Loss").first.click() if q.locator(".docktabs [role=tab]:text-is('Loss')").count() else None
        settle(q); shot(q, "5-loss")
        q.click("#fold"); q.select_option("#losses", "none"); settle(q); state(q, "no data term"); shot(q, "6-only")
        q.select_option("#losses", index=2); settle(q); state(q, "data term again")
        q.fill("#new-equation", "y' = -y"); q.click("#add-equation"); settle_error(q); state(q, "wrong"); shot(q, "7-wrong")
        q.reload(); q.wait_for_timeout(2500); state(q, "after a reload")
    def settle_error(q): q.wait_for_timeout(2500)
    def law():
        q = fresh(); i = q.evaluate("[...document.querySelectorAll('#example option')].find(o => /oscill|Damped|u''/i.test(o.textContent))?.value"); say("example", i, q.evaluate("[...document.querySelectorAll('#example option')].map(o => o.textContent).join(' | ')")); q.select_option("#example", i); settle(q); settle(q); state(q, "law"); shot(q, "8-law"); q.click("#fold"); settle(q); shot(q, "9-law-open")
    def training():
        q = fresh(); q.evaluate("document.querySelectorAll('#setup details').forEach(d => d.open = true)"); q.wait_for_timeout(300)
        say("controls", q.evaluate("[...document.querySelectorAll('#training-controls [data-name], #spread [data-name]')].map(e => e.dataset.name + ': ' + e.innerText.replace(/\\s+/g, ' ')).join(' | ')"))
        q.evaluate("document.querySelector('#training-controls').scrollIntoView({block: 'end'})"); shot(q, "a-training")
        for how in ("xavier", "he", "normal", "uniform"):
            q.locator("[data-name=draws] select, select[data-name=draws]").first.select_option(how); q.click("#shuffle"); settle(q); say(how, q.evaluate("JSON.stringify([...document.querySelectorAll('#weights input[type=number]')].map(e => e.value))"))
        q.evaluate("document.querySelector('#spread').scrollIntoView({block: 'center'})"); shot(q, "b-start")
    def phone():
        h = dict(p.devices["Pixel 7"]); h.pop("default_browser_type"); q = fresh(**h); state(q, "phone"); shot(q, "c-phone")
    {"1": lambda: run("mixed", mixed), "2": lambda: (run("law", law), run("training", training), run("phone", phone))}[os.environ["PART"]]()
