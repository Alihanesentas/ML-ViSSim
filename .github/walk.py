"""Scratch: the lab from a fresh clone, as somebody new would use it. Only what can be clicked is clicked."""
import base64, io, json, os, time, urllib.request
from PIL import Image
from playwright.sync_api import sync_playwright
base = "http://127.0.0.1:5077/"
begun = time.time()
while time.time() - begun < 300:
    try: urllib.request.urlopen(base + "health"); break
    except OSError: time.sleep(1)
print("NOTE ready after", round(time.time() - begun), "s")
def shot(name):
    im = Image.open(io.BytesIO(page.screenshot())).convert("RGB"); o = io.BytesIO(); im.save(o, "WEBP", quality=90); t = base64.b64encode(o.getvalue()).decode()
    for k in range(0, len(t), 20000): print("PART", name + ".webp", t[k:k + 20000])
def quiet(more=2500): page.wait_for_timeout(600); page.wait_for_function("!document.body.hasAttribute('aria-busy')", timeout=60000); page.wait_for_timeout(more)
def add(name): page.click("#plus"); page.fill("#menu input", name); page.press("#menu input", "Enter"); page.wait_for_timeout(1200)
def example(name): page.select_option("#example", label=name); quiet()
def said(one): return page.locator(f"[data-screen={one}] .said").first.inner_text()
def math(): return page.evaluate("[...document.querySelectorAll('.maths > *')].map((n) => n.innerText.replace(/\s+/g, ' '))")[:10]
def close(*names):
    for one in names: page.locator(f"[data-screen={one}] button[aria-label^=Close]").first.click()
def step(name, act):
    t = time.time()
    try: act()
    except Exception as e: print("ERROR step", name, str(e)[:500].replace("\n", " ~ "))
    print("NOTE took", name, round(time.time() - t, 1), "s", "| message:", page.locator("#message").inner_text())
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"]); page = b.new_page(viewport={"width": 1440, "height": 900}); page.set_default_timeout(15000)
    page.on("pageerror", lambda e: print("ERROR", e, (e.stack or "")[:400].replace("\n", " ~ "))); page.on("response", lambda r: print("CON", r.status, r.url, r.text()[:200]) if r.status >= 400 else None)
    page.goto(base + "playground.html"); page.wait_for_timeout(6000); shot("w0-first")
    def tour():
        for k in range(6): shot(f"w0-tour{k + 1}") if k in (0, 1, 4) else None; page.locator("#card .next").click(); page.wait_for_timeout(1200)
        shot("w0-after")
    step("tour", tour)
    def table():
        page.get_by_text("Own table").first.click(); page.wait_for_timeout(500); page.set_input_files("#file", "/tmp/diabetes.csv"); quiet(4000); print("NOTE table", said("predictions"), page.locator("#read").inner_text()); shot("w1-table")
    step("table", table)
    def groups():
        close("training"); add("Groups"); page.wait_for_timeout(1500); page.locator("[data-screen=groups] .deeds .text").click(); quiet(4000); print("NOTE groups", said("predictions"), said("features")); shot("w2-groups")
    step("groups", groups)
    def term():
        page.locator("[data-screen=features] h2").click(); page.wait_for_timeout(400); row = page.locator(".maths .term", has=page.locator(".switch")).last; row.scroll_into_view_if_needed(); row.hover(); print("NOTE off", row.inner_text().replace("\n", " ")); row.locator(".switch").click(); quiet(); print("NOTE term", said("predictions"), page.locator("#take-back").inner_text()); shot("w3-term")
    step("term", term)
    def compare():
        close("data"); add("Compare"); page.locator("[data-screen=compare] .begin").click(); page.wait_for_function("/error on new/.test(document.querySelector('[data-screen=compare] .said').textContent)", timeout=120000); page.wait_for_timeout(300); shot("w4-compare")
    step("compare", compare)
    def both():
        example("Few rows and a law in one cost"); page.locator("[data-screen=loss] h2").click(); page.wait_for_timeout(300); print("NOTE both", math()); shot("w5-law")
        page.locator(".maths .factor").nth(1).fill("0.001"); page.keyboard.press("Enter"); quiet(); shot("w5-less"); print("NOTE less", math(), said("features"))
    step("both", both)
    def spring():
        example("A spring that comes to rest"); print("NOTE spring", page.evaluate("[...document.querySelectorAll('.screen')].map((s) => s.dataset.screen + ': ' + (s.querySelector('.said')?.innerText ?? ''))")); shot("w6-spring")
        close("training"); add("Checks"); page.wait_for_timeout(1500); page.locator(".checks button:visible").first.click(); page.wait_for_function("![...document.querySelectorAll('.checks section p')].some((p) => p.textContent === '…')", timeout=60000); print("NOTE checks", page.locator(".checks").inner_text().replace("\n", " ")); shot("w7-checks")
    step("spring", spring)
    def lens():
        example("A wave that dies away"); page.click("#plus"); page.click("#menu button:text-is('The cost')"); page.wait_for_timeout(2500); page.locator("[data-screen=training] button[aria-label='How the cost bends here']").click(); page.locator("[data-screen=training] h2").click(); page.wait_for_timeout(1500); print("NOTE lens", said("training"), math()); shot("w8-lens")
        close("loss", "features"); add("Basins"); page.locator("[data-screen=basins] .begin").click(); page.wait_for_function("/different ends|same answer/.test(document.querySelector('[data-screen=basins] .said').textContent)", timeout=120000); page.wait_for_timeout(500); print("NOTE basins", said("basins")); shot("w9-basins")
    step("lens", lens)
    def methods():
        example("Ten features, five of them useless"); page.click("#plus"); page.click("#menu button:text-is('Other methods')"); page.wait_for_timeout(5000); print("NOTE methods", said("ready"), said("finder"), said("groups")); shot("w10-methods"); add("learning agent"); page.wait_for_timeout(5000); shot("w11-maze")
    step("methods", methods)
    print("NOTE server", "ok" if urllib.request.urlopen(base + "health").status == 200 else "gone")
