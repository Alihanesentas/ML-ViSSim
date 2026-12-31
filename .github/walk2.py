"""Scratch: the lab from a fresh clone, as somebody new would use it. Only what can be clicked is clicked."""
import base64, io, time, urllib.request
from PIL import Image
from playwright.sync_api import sync_playwright
base = "http://127.0.0.1:5077/"; begun = time.time()
while time.time() - begun < 300:
    try: urllib.request.urlopen(base + "health"); break
    except OSError: time.sleep(1)
print("NOTE ready after", round(time.time() - begun), "s")
def shot(name):
    im = Image.open(io.BytesIO(page.screenshot())).convert("RGB"); o = io.BytesIO(); im.save(o, "WEBP", quality=90); t = base64.b64encode(o.getvalue()).decode()
    for k in range(0, len(t), 20000): print("PART", name + ".webp", t[k:k + 20000])
def quiet(more=2000): page.wait_for_timeout(600); page.wait_for_function("!document.body.hasAttribute('aria-busy')", timeout=60000); page.wait_for_timeout(more)
def said(one): return page.locator(f"#screens [data-screen={one}] .said").first.inner_text()
def add(word):
    page.click("#plus") if not page.locator("#shelf").is_visible() else None
    page.fill("#shelf [type=search]", word); page.press("#shelf [type=search]", "Enter"); page.wait_for_timeout(1500); page.fill("#shelf [type=search]", "")
def step(name, act):
    t = time.time()
    try: act()
    except Exception as e: print("ERROR step", name, str(e)[:500].replace("\n", " ~ "))
    print("NOTE took", name, round(time.time() - t, 1), "s | message:", page.locator("#message").inner_text(), "| problems:", page.locator("#pane-problems").text_content()[:200])
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"]); page = b.new_page(viewport={"width": 1440, "height": 900}); page.set_default_timeout(15000)
    page.on("pageerror", lambda e: print("ERROR", e, (e.stack or "")[:400].replace("\n", " ~ "))); page.on("response", lambda r: print("CON", r.status, r.url, r.text()[:200]) if r.status >= 400 else None)
    page.goto(base); page.wait_for_timeout(3000); page.goto(base); page.wait_for_timeout(3000); print("NOTE the bare address the second time", page.url[:60]); page.goto(base + "playground.html"); page.wait_for_timeout(6000); shot("w0-first")
    def tour():
        page.click("#tour"); page.wait_for_timeout(700)
        for k in range(7): shot(f"w0-tour{k + 1}") if k in (0, 1, 2) else None; page.locator("#card .next").click(); page.wait_for_timeout(700)
    step("tour", tour)
    def table(): page.set_input_files("#file", "/tmp/diabetes.csv"); quiet(3000); print("NOTE table", said("table"), page.locator("#read").inner_text(), [n for n in page.evaluate("[...document.querySelectorAll('#screens > .screen')].map((s) => s.dataset.screen)")]); shot("w1-table")
    step("table", table)
    def predictions(): add("Predictions"); print("NOTE predictions", said("predictions")); add("Clusters"); page.wait_for_timeout(2000); page.locator("[data-screen=groups] .deeds .text").click(); quiet(3000); print("NOTE clusters as features", said("predictions"), said("features")); shot("w2")
    step("predictions", predictions)
    def compare(): add("Cross-validation"); page.locator("[data-screen=compare] .begin").click(); page.wait_for_function("/test error/.test(document.querySelector('[data-screen=compare] .said').textContent)", timeout=120000); shot("w3")
    step("compare", compare)
    def checks(): page.click("#below [role=tab]:has-text('Checks')"); page.wait_for_timeout(1500); [page.locator("#pane-checks button:visible:has-text('Run')").first.click() or page.wait_for_timeout(12000) for _ in range(2)]; print("NOTE checks", page.locator("#pane-checks").inner_text().replace("\n", " | ")[:1200]); shot("w4")
    step("checks", checks)
    def both(): page.select_option("#example", label="Physics-informed loss, twelve rows"); quiet(); add("Loss"); shot("w5"); print("NOTE both", said("loss"))
    step("both", both)
    def spring(): page.select_option("#example", label="Damped spring"); quiet(3000); add("Residual"); print("NOTE spring", said("equation")); shot("w6")
    step("spring", spring)
    def simulation(): add("Q-learning"); page.wait_for_timeout(4000); page.locator("#screens [data-screen=maze] [aria-label^=Enlarge]").click(); page.wait_for_timeout(1500); shot("w7"); page.click(".to-lab"); page.wait_for_timeout(800); shot("w8")
    step("simulation", simulation)
    def theme(): page.click("#theme"); page.wait_for_timeout(1500); shot("w9")
    step("theme", theme)
