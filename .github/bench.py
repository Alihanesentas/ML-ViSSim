"""Scratch, not for main: how long a picture takes with and without the numbers of the steps."""
import json, subprocess, sys, time, urllib.request
from pathlib import Path
from playwright.sync_api import sync_playwright
root = Path(__file__).parents[1]
server = subprocess.Popen([sys.executable, "app.py"], cwd=root / "backend", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
base = "http://127.0.0.1:5000/"
for _ in range(60):
    try: urllib.request.urlopen(base); break
    except OSError: time.sleep(0.5)
RUN = """async () => {
  const { Values } = await import(new URL('js/surface/values.js', location.href)), draw = Values.prototype.draw, one = { ms: [], signs: [] };
  Values.prototype.draw = function (...a) { const t = performance.now(), r = draw.apply(this, a); one.ms.push(performance.now() - t); one.signs.push(this.letters.count); return r; };
  const c = document.querySelector('#surface'), b = c.getBoundingClientRect(), gaps = []; let last = performance.now();
  const begun = last;
  await new Promise((done) => { const next = (now) => { gaps.push(now - last); last = now; const t = (now - begun) / 1000;
    c.dispatchEvent(new WheelEvent('wheel', { deltaY: t % 6 < 3 ? -14 : 14, clientX: b.left + b.width * .47, clientY: b.top + b.height * .42, bubbles: true, cancelable: true }));
    if (t < 12) requestAnimationFrame(next); else done(); }; requestAnimationFrame(next); });
  Values.prototype.draw = draw;
  const q = (l, p) => { const s = [...l].sort((a, b) => a - b); return s.length ? +s[Math.floor(p * (s.length - 1))].toFixed(2) : 0; };
  return { frames: gaps.length, gap: [q(gaps, .5), q(gaps, .95)], numbers: [q(one.ms, .5), q(one.ms, .95), q(one.ms, 1)], signs: [q(one.signs, .5), q(one.signs, 1)], steps: c.dataset.steps };
}"""
with sync_playwright() as p:
    browser = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
    for name, w, h, slow in [("desktop", 1440, 900, 1), ("phone, processor 4x slower", 390, 844, 4)]:
        page = browser.new_page(viewport={"width": w, "height": h})
        page.on("pageerror", lambda e: print("ERROR bench", e))
        page.add_init_script("Storage.prototype.getItem = new Proxy(Storage.prototype.getItem, {apply: (t, s, a) => /tour|seen/i.test(a[0]) ? '1' : Reflect.apply(t, s, a)});")
        page.goto(base + "index.html"); page.wait_for_timeout(1500)
        page.wait_for_function("!document.body.hasAttribute('aria-busy')", timeout=90000)
        for more in ("Adam", "RMSProp"):
            page.evaluate("(a) => { const s = document.querySelector('.plus select'); s.value = a; s.dispatchEvent(new Event('change', { bubbles: true })); }", more); page.wait_for_timeout(2500)
        page.context.new_cdp_session(page).send("Emulation.setCPUThrottlingRate", {"rate": slow})
        print("CHECK gpu", page.evaluate("(() => { const g = document.createElement('canvas').getContext('webgl2'), i = g.getExtension('WEBGL_debug_renderer_info'); return i && g.getParameter(i.UNMASKED_RENDERER_WEBGL); })()"))
        for on in ("on", "off", "on", "off"):
            if (page.get_attribute("#company .turn", "aria-pressed") == "true") != (on == "on"): page.evaluate("document.querySelector('#company .turn').click()")
            page.wait_for_timeout(600)
            print("CHECK bench", name, on, json.dumps(page.evaluate(RUN)))
        page.close()
    browser.close()
server.terminate()
