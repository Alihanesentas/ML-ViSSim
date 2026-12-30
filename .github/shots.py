"""Scratch, not for main: pictures of the intro as text in the log."""
import base64, io, json, os, subprocess, sys, time, urllib.request
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright
root = Path(__file__).parents[1]
def put(name, raw):
    text = base64.b64encode(raw).decode()
    for k in range(0, len(text), 20000): print("PART", name, text[k:k + 20000])
wanted = json.loads((root / ".github" / "shots.json").read_text())
part, parts = map(int, os.environ.get("PART", "1/1").split("/"))
if any(o.get("record") for o in wanted) and part == 1:
    r = subprocess.run([sys.executable, "-m", "tests.unit.record_slides"], cwd=root / "backend", capture_output=True, text=True); print("CHECK RECORD", r.stdout.replace("\n", " "), r.stderr[-1500:])
    for f in (root / "frontend/assets/slides").glob("*.json"): put(f.name, f.read_bytes())
if any(o.get("record") for o in wanted) and part != 1:
    subprocess.run([sys.executable, "-m", "tests.unit.record_slides"], cwd=root / "backend", capture_output=True)
wanted = [o for o in wanted if not o.get("record")][part - 1::parts]
server = subprocess.Popen([sys.executable, "app.py", "--quiet"], cwd=root / "backend", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
base = "http://127.0.0.1:5000/"
for _ in range(60):
    try: urllib.request.urlopen(base); break
    except OSError: time.sleep(0.5)
def keep(name, raw, most, quality=80):
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    image.thumbnail((most, 4000)); out = io.BytesIO(); image.save(out, "WEBP", quality=quality); put(name + ".webp", out.getvalue())
LOOK = """() => { const out = [], slide = document.querySelector('.slide:not([inert])'); if (!slide) return 'no slide';
 const t = slide.querySelector('.telling') ?? slide; if (t.scrollHeight > t.clientHeight + 1) out.push('telling scrolls ' + (t.scrollHeight - t.clientHeight));
 for (const e of document.querySelectorAll('button, .slide:not([inert]) a')) { const b = e.getBoundingClientRect(); if (b.width && (b.left < -1 || b.right > innerWidth + 1)) out.push('off ' + e.textContent); if (b.width && innerWidth < 500 && b.height < 40) out.push('small ' + e.textContent + ' ' + Math.round(b.height)); }
 if (document.documentElement.scrollWidth > innerWidth) out.push('page wide ' + document.documentElement.scrollWidth);
 const s = slide.querySelector('.stage'); if (s) out.push('stage ' + s.clientWidth + 'x' + s.clientHeight); return out.join('; '); }"""
with sync_playwright() as p:
    browser = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
    for one in wanted:
        try:
            phone = one.get("w", 1440) < 500 or one.get("h", 900) < 480
            context = browser.new_context(viewport={"width": one.get("w", 1440), "height": one.get("h", 900)}, is_mobile=phone, has_touch=phone, device_scale_factor=one.get("sharp", 1), reduced_motion="reduce" if one.get("calm", 1) else "no-preference")
            page = context.new_page()
            page.on("pageerror", lambda e: print("CHECK ERROR", one["name"], e))
            page.on("console", lambda m: print("CHECK CONSOLE", one["name"], m.text[:300]) if m.type in ("error", "warning") and "GL Driver" not in m.text and "GPU stall" not in m.text else None)
            if one.get("light"): page.add_init_script("localStorage.setItem('theme', 'light')")
            t = time.time(); page.goto(base + one.get("url", "slides.html")); page.wait_for_selector(".slide h2", timeout=20000); print("CHECK FIRST", one["name"], round(time.time() - t, 2))
            for k in one.get("slides", range(7)):
                page.evaluate("(k) => { document.querySelectorAll('footer nav button')[k].click(); }", k)
                page.wait_for_function("(k) => !document.getElementById('slide-' + k).inert && (k === 6 || !document.querySelector('#slide-' + k + ' .player').hidden)", arg=k, timeout=60000)
                page.wait_for_timeout(1500)
                at = one.get("at")
                if at is not None and k < 6:
                    page.evaluate("([k, at]) => { const b = document.querySelector('#slide-' + k + ' input'); b.value = at * b.max; b.dispatchEvent(new Event('input')); }", [k, at]); page.wait_for_timeout(900)
                for js in one.get("js", []): page.evaluate(js); page.wait_for_timeout(900)
                print("CHECK LOOK", one["name"], k, page.evaluate(LOOK))
                keep(f"{one['name']}-{k + 1}", page.screenshot(), one.get("max", 1440))
            for js in one.get("then", []): print("CHECK THEN", page.evaluate(js)); page.wait_for_timeout(1500)
            if one.get("then"): keep(f"{one['name']}-end", page.screenshot(), 1440)
            context.close()
        except Exception as e:
            print("CHECK ERROR", one["name"], str(e)[:600].replace("\n", " "))
    browser.close()
server.terminate()
