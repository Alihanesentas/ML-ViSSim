"""Scratch: the preview as a phone meets it."""
import base64, io, os, time
from PIL import Image
from playwright.sync_api import sync_playwright
S = os.environ["BASE"]; READY = "document.body && !document.body.hasAttribute('aria-busy') && window.desk?.board.model"
def shot(page, name):
    im = Image.open(io.BytesIO(page.screenshot())).convert("RGB"); im = im.resize((im.width // 2, im.height // 2)); o = io.BytesIO(); im.save(o, "WEBP", quality=85); t = base64.b64encode(o.getvalue()).decode()
    for k in range(0, len(t), 20000): print("PART", name + ".webp", t[k:k + 20000])
say = lambda *a: print("NOTE", *a)
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"]); h = dict(p.devices["Pixel 7"]); h.pop("default_browser_type")
    c = b.new_context(**h); page = c.new_page(); page.set_default_timeout(60000)
    page.on("pageerror", lambda e: print("ERROR page", str(e)[:300])); page.on("console", lambda m: print("CON", m.text[:300]) if m.type == "error" else None)
    page.on("requestfailed", lambda r: print("ERROR failed", r.url[:160], r.failure)); page.on("response", lambda r: print("ERROR status", r.status, r.url[:160]) if r.status >= 400 else None)
    t = time.time(); page.goto(S + "playground.html"); say("answered", round(time.time() - t, 1), page.title()); page.get_by_role("button", name="Open the page").tap(); t = time.time(); page.wait_for_function(READY); say("first picture", round(time.time() - t, 1)); page.wait_for_timeout(1500); shot(page, "p1")
    def step(name, act):
        try: act()
        except Exception as e: print("ERROR", name, str(e)[:300].replace("\n", " ~ ")); shot(page, "bad-" + name)
    def python():
        page.wait_for_function("!document.querySelector('#loading')", timeout=120000); say("python there", round(time.time() - t, 1))
    def train():
        page.locator("#foot").get_by_role("button", name="Settings").tap(); page.wait_for_timeout(400); a = time.time(); page.select_option("#example", "2"); page.wait_for_timeout(300); page.wait_for_function(READY, timeout=120000); say("another example trained", round(time.time() - a, 1), page.locator("#message").text_content()); page.locator("#foot").get_by_role("button", name="Settings").tap(); page.wait_for_timeout(400)
        page.get_by_role("tab", name="Training", exact=True).tap(); page.wait_for_timeout(900); shot(page, "p2"); page.tap("#play"); page.wait_for_timeout(1500); say("playing", page.locator("#now").text_content()); shot(page, "p3"); page.tap("#play")
    def maze(): page.goto(S + "maze.html"); f = page.wait_for_selector("#screens iframe").content_frame(); f.wait_for_function("!document.body.hasAttribute('aria-busy')", timeout=60000); page.wait_for_timeout(1500); shot(page, "p4"); say("maze", page.url, f.url)
    def split():
        page.goto(S + "playground.html"); page.wait_for_function(READY); page.locator("#foot").get_by_role("button", name="Settings").tap(); page.locator("#data-part legend button:not(.info)").tap(); page.wait_for_timeout(500)
        part = page.locator("#split, .split, [class*=split]").first; part.scroll_into_view_if_needed(); page.wait_for_timeout(500); shot(page, "q1"); say("split", part.bounding_box(), page.evaluate("[document.querySelector('#setup').scrollWidth, innerWidth]"))
        page.locator("#foot").get_by_role("button", name="Screens").tap(); page.wait_for_timeout(400); page.locator("#shelf .good", has_text="Loss").first.tap(); page.wait_for_timeout(2500); shot(page, "q2")
    def equations():
        page.goto("about:blank"); page.goto(S + "maze.html"); page.wait_for_timeout(4000); page.get_by_role("button", name="Back to the lab").tap(); page.wait_for_timeout(1500); page.get_by_role("tab", name="Math", exact=True).tap(); page.wait_for_timeout(1500); shot(page, "q3")
    for one in (python, split, equations): step(one.__name__, one)
