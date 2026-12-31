"""Scratch: the live site as a visitor meets it, on a desk and on an Android phone."""
import base64, io, os, time
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright
S = "https://alihanesentas.github.io/ML-ViSSim/"
def shot(page, name):
    im = Image.open(io.BytesIO(page.screenshot())).convert("RGB"); o = io.BytesIO(); im.save(o, "WEBP", quality=88); t = base64.b64encode(o.getvalue()).decode()
    for k in range(0, len(t), 20000): print("PART", name + ".webp", t[k:k + 20000])
say = lambda *a: print("NOTE", *a)
READY = "!document.body.hasAttribute('aria-busy') && window.desk?.board.model"
Path("/tmp/evler.csv").write_text("alan,oda,yas,fiyat\n" + "\n".join(f"{40 + 7 * k % 90},{1 + k % 4},{k * 13 % 50},{100 + 3 * (40 + 7 * k % 90) - k * 13 % 50}" for k in range(80)))
def step(name, act):
    try: act()
    except Exception as e: print("ERROR", name, str(e)[:400].replace("\n", " ~ "))
which = os.environ["WHICH"]
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
    how = dict(p.devices["Pixel 7"]) if which == "phone" else {"viewport": {"width": 1440, "height": 900}}
    how.pop("default_browser_type", None)
    c = b.new_context(**how); page = c.new_page(); page.set_default_timeout(60000)
    page.on("pageerror", lambda e: print("ERROR page", str(e)[:300])); page.on("console", lambda m: print("CON", m.text[:200]) if m.type == "error" else None)
    if which == "phone":
        cdp = c.new_cdp_session(page); cdp.send("Network.enable"); cdp.send("Network.emulateNetworkConditions", {"offline": False, "latency": 60, "downloadThroughput": 12e6 / 8, "uploadThroughput": 4e6 / 8}); cdp.send("Emulation.setCPUThrottlingRate", {"rate": 4})
    def intro():
        t = time.time(); page.goto(S); page.wait_for_function("document.body.dataset.part"); say("intro", round(time.time() - t, 1), page.url); page.wait_for_timeout(1500); shot(page, "intro")
        page.get_by_role("link", name="Open the lab").scroll_into_view_if_needed(); page.wait_for_timeout(1500); shot(page, "intro-end")
    def lab():
        t = time.time(); page.get_by_role("link", name="Open the lab").click(); page.wait_for_function(READY); first = time.time() - t
        say("lab first picture", round(first, 1), page.url[:80]); page.wait_for_timeout(2500); shot(page, "lab"); say("sideways", page.evaluate("[document.documentElement.scrollWidth, innerWidth]"))
        page.wait_for_function("!document.querySelector('#loading')", timeout=120000); say("note gone", round(time.time() - t, 1))
        page.locator("[data-screen=training]").first.scroll_into_view_if_needed(); page.wait_for_timeout(800); shot(page, "training")
    def python():
        t = time.time(); page.select_option("#example", "2"); page.wait_for_timeout(300); page.wait_for_function(READY, timeout=180000); say("another example, Python loads", round(time.time() - t, 1))
        t = time.time(); page.select_option("#example", "1"); page.wait_for_timeout(300); page.wait_for_function(READY, timeout=180000); say("one more, Python there", round(time.time() - t, 1))
    def own():
        t = time.time(); page.set_input_files("#file", "/tmp/evler.csv"); page.wait_for_function("document.querySelector('#file-note').textContent.includes('80')", timeout=120000); page.wait_for_timeout(300); page.wait_for_function(READY, timeout=120000); page.wait_for_timeout(1500)
        say("own table", round(time.time() - t, 1), page.locator("#file-note").text_content(), page.evaluate("desk.board.model.weights.join()"), page.evaluate("[...desk.troubles.values()].map((t) => t.text).join()"), page.locator("#message").text_content()); page.locator("#screens").scroll_into_view_if_needed(); page.wait_for_timeout(500); shot(page, "table")
    def maze():
        t = time.time(); page.goto(S + "maze.html"); f = page.wait_for_selector("#screens .full iframe").content_frame(); f.wait_for_function("!document.body.hasAttribute('aria-busy') && document.querySelector('#scores strong')", timeout=120000); say("maze", round(time.time() - t, 1), page.url[:80]); page.wait_for_timeout(2500); shot(page, "maze")
    def back(): page.get_by_role("button", name="Back to the lab").click(); page.wait_for_timeout(2500); shot(page, "maze-back"); say("layout", page.evaluate("JSON.stringify(desk.layout)"))
    def plus(): page.goto(S + "playground.html"); page.wait_for_function(READY); page.click("#plus"); page.wait_for_timeout(1500); shot(page, "library")
    for one in (intro, lab, python, own, maze, back, plus): step(one.__name__, one)
