"""Scratch, not for main: a film of the first page, one picture for every 1/30 s of the page's own clock."""
import base64, os, subprocess, sys, time, urllib.request
from pathlib import Path
from playwright.sync_api import sync_playwright
root = Path(__file__).parents[1]
server = subprocess.Popen([sys.executable, "app.py"], cwd=root / "backend", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
base = "http://127.0.0.1:5000/"
for _ in range(60):
    try: urllib.request.urlopen(base); break
    except OSError: time.sleep(0.5)
FIND = """([x, y]) => { const c = [...document.querySelectorAll('#surface, .pane canvas')].find((o) => { const b = o.getBoundingClientRect(); return x >= b.left && x < b.right && y >= b.top && y < b.bottom; }), spots = [];
  for (let i = -26; i <= 26; i++) for (let j = -26; j <= 26; j++) spots.push([x + 9 * i, y + 9 * j, i * i + j * j]);
  spots.sort((a, b) => a[2] - b[2]);
  for (const [a, b] of spots) { if (document.elementFromPoint(a, b) !== c) continue; c.dispatchEvent(new PointerEvent('pointermove', { clientX: a, clientY: b, bubbles: true, pointerType: 'mouse' }));
    if (c.classList.contains('on-step')) { const r = c.parentElement.querySelector('.step-dot.hint').getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; } }
  return null; }"""
W, H = 1500, 900
with sync_playwright() as p:
    browser = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
    page = browser.new_page(viewport={"width": W, "height": H})
    page.on("pageerror", lambda e: print("ERROR film", e))
    page.add_init_script("Storage.prototype.getItem = new Proxy(Storage.prototype.getItem, {apply: (t, s, a) => /tour|seen/i.test(a[0]) ? '1' : Reflect.apply(t, s, a)});")
    page.clock.install()
    page.goto(base + "index.html"); page.wait_for_timeout(2500)
    page.wait_for_function("!document.body.hasAttribute('aria-busy')", timeout=90000)
    page.evaluate("(() => { const s = document.querySelector('.plus select'); s.value = 'Adam'; s.dispatchEvent(new Event('change', { bubbles: true })); })()")
    page.wait_for_timeout(2500)
    page.select_option("#speed", "10")
    page.evaluate("(() => { const t = document.querySelector('#time'); t.value = 60; t.dispatchEvent(new Event('input')); })()")
    page.wait_for_timeout(700)
    page.clock.pause_at(page.evaluate("Date.now()") + 1500)
    stage = page.locator("#stage").bounding_box()
    n = 0
    def roll(seconds, zoom=0):
        global n
        for _ in range(max(round(seconds * 30), 1)):
            if zoom: page.mouse.wheel(0, zoom)
            page.clock.run_for(33.4)
            page.screenshot(path=f"/tmp/f{n:04d}.jpg", type="jpeg", quality=90, clip=stage, animations="allow"); n += 1
    page.evaluate("""() => { const c = document.createElement('div'); c.innerHTML = '<svg width="22" height="22" viewBox="0 0 24 24"><path d="M4 2 20 13l-7 1 4 7-3 1-4-7-6 5z" style="fill:#fff;stroke:#000;stroke-width:1.5"/></svg>'; c.style.cssText = 'position:fixed;left:0;top:0;z-index:99;pointer-events:none'; document.body.append(c); window.addEventListener('pointermove', (e) => { if (e.isTrusted) c.style.transform = `translate(${e.clientX - 3}px,${e.clientY - 2}px)`; }, true); }""")
    x, y = stage["x"] + stage["width"] * .75, stage["y"] + stage["height"] * .72
    page.mouse.move(x, y); begun = time.time()
    def go(fx, fy, seconds=.7, dot=True):
        global x, y
        to = [stage["x"] + stage["width"] * fx, stage["y"] + stage["height"] * fy]
        if dot: to = page.evaluate(FIND, to) or to
        a, b, count = x, y, int(seconds * 30)
        for k in range(1, count + 1):
            t = k / count; t = t * t * (3 - 2 * t); page.mouse.move(a + t * (to[0] - a), b + t * (to[1] - b)); roll(1 / 30)
        x, y = to
    def click(): page.mouse.click(x, y)
    roll(1.0); go(.42, .38); roll(.3); click(); roll(1.3)
    go(.5, .52); roll(.2); click(); roll(1.2)
    roll(2.4, -10); roll(1.0)
    go(.58, .62); roll(.2); click(); roll(1.3)
    page.mouse.down(); go(.72, .56, 1.4, False); page.mouse.up(); roll(1.0)
    roll(2.6, 11); roll(.6)
    go(.16, .5, .7, False); click(); roll(1.0)
    print("FRAMES", n, "in", round(time.time() - begun))
    browser.close()
server.terminate()
if subprocess.run(["which", "ffmpeg"]).returncode: subprocess.run("sudo apt-get install -y -q ffmpeg > /dev/null", shell=True, check=True)
subprocess.run("ffmpeg -y -loglevel error -framerate 30 -i /tmp/f%04d.jpg -vf 'pad=ceil(iw/2)*2:ceil(ih/2)*2' -c:v libx264 -crf 23 -preset slow -pix_fmt yuv420p -movflags +faststart /tmp/film.mp4", shell=True, check=True)
text = base64.b64encode(Path("/tmp/film.mp4").read_bytes()).decode()
print("SHOT film", (0, 0), len(text))
for k in range(0, len(text), 20000): print("PART", "film", text[k:k + 20000])
