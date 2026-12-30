"""Scratch, not for main: pictures of pages as text in the log."""
import base64, io, json, os, subprocess, sys, time, urllib.request
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright
root = Path(__file__).parents[1]
server = subprocess.Popen([sys.executable, "app.py", "--quiet"], cwd=root / "backend", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
base = "http://127.0.0.1:5000/"
for _ in range(60):
    try: urllib.request.urlopen(base); break
    except OSError: time.sleep(0.5)
wanted = json.loads((root / ".github" / "shots.json").read_text())
part, parts = map(int, os.environ.get("PART", "1/1").split("/"))
wanted = wanted[part - 1::parts]
INIT = "Storage.prototype.getItem = new Proxy(Storage.prototype.getItem, {apply: (t, s, a) => /tour|seen/i.test(a[0]) ? '1' : Reflect.apply(t, s, a)});"
def keep(name, raw, most, quality=78):
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    image.thumbnail((most, 4000)); out = io.BytesIO(); image.save(out, "WEBP", quality=quality)
    text = base64.b64encode(out.getvalue()).decode()
    print("SHOT", name, image.size, len(text))
    for k in range(0, len(text), 20000): print("PART", name, text[k:k + 20000])
OUT = """() => { const b = document.querySelector('#info').getBoundingClientRect(), s = document.querySelector('.info[aria-expanded]'); const h = (s?.closest('.setting, .row, .switch, .toggle, .wide, #player, #places, .tabs') ?? s)?.getBoundingClientRect();
 return [b.left, b.top, b.right, b.bottom].map(Math.round).join() + ' of ' + innerWidth + 'x' + innerHeight + (h && b.left < h.right && h.left < b.right && b.top < h.bottom && h.top < b.bottom ? ' COVERS' : ''); }"""
with sync_playwright() as p:
    browser = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
    for one in wanted:
        try:
            phone = one.get("w", 1440) < 500
            page = browser.new_page(viewport={"width": one.get("w", 1440), "height": one.get("h", 900)}, is_mobile=phone, has_touch=phone, device_scale_factor=one.get("sharp", 1))
            page.on("pageerror", lambda e: print("CHECK ERROR", one["name"], e))
            page.on("console", lambda m: print("CHECK CONSOLE", one["name"], m.text[:200]) if m.type == "error" else None)
            page.add_init_script(INIT)
            page.goto(base + one["url"]); page.wait_for_timeout(1000)
            page.wait_for_function("!document.body.hasAttribute('aria-busy')", timeout=90000)
            page.wait_for_timeout(one.get("wait", 600))
            for js in one.get("js", []): page.evaluate(js); page.wait_for_timeout(900)
            if one.get("missing", 1):
                found = set(page.evaluate("import('/js/core/help.js').then((m) => m.missing())"))
                options = page.eval_on_selector_all("#method option", "(all) => all.map((o) => o.value)") if "lab.html" in one["url"] or "borders" in one["url"] else []
                for value in options:
                    page.select_option("#method", value); page.wait_for_timeout(120)
                    found |= {f"{value}/{x}" for x in page.evaluate("import('/js/core/help.js').then((m) => m.missing())")}
                print("CHECK MISSING", one["name"], json.dumps(sorted(found), ensure_ascii=False)[:6000])
                if options: page.select_option("#method", options[0]); page.wait_for_timeout(300)
            tell, seen = "import('/js/core/help.js').then((m) => m.missing())", {}
            def look(where):
                page.wait_for_timeout(250)
                for x in page.evaluate(tell): seen.setdefault(x, where)
            if one.get("examples"):
                for value in page.eval_on_selector_all("#example option", "(all) => all.filter((o) => !o.disabled).map((o) => o.value)"):
                    try:
                        page.select_option("#example", value, timeout=5000); page.wait_for_timeout(500)
                        page.wait_for_function("!document.body.hasAttribute('aria-busy')", timeout=25000)
                    except Exception as e: print("CHECK SLOW", one["name"], value)
                    page.evaluate("document.querySelectorAll('details').forEach((d) => { d.open = true; })")
                    look(f"example {value}")
            for js in one.get("states", []):
                page.evaluate(js); page.wait_for_timeout(700)
                try: page.wait_for_function("!document.body.hasAttribute('aria-busy')", timeout=25000)
                except Exception: print("CHECK SLOW", one["name"], js[:60])
                look(js[:70])
            if seen: print("CHECK MISSING STATES", one["name"], json.dumps(seen, ensure_ascii=False)[:6000])
            for k, over in enumerate(one.get("over", [])):
                if over:
                    sign = page.locator(over).first
                    sign.scroll_into_view_if_needed(); page.wait_for_timeout(150)
                    if phone: sign.tap()
                    else: sign.hover()
                    page.wait_for_timeout(250)
                    print("CHECK BOX", one["name"], k, page.evaluate(OUT))
                raw = page.screenshot()
                keep(f"{one['name']}-{k}", raw, one.get("max", 1440))
                page.keyboard.press("Escape"); page.mouse.move(5, 5); page.wait_for_timeout(200)
            page.close()
        except Exception as e:
            print("CHECK ERROR", one["name"], str(e)[:400].replace("\n", " "))
    browser.close()
server.terminate()
