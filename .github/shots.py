"""Scratch, not for main: pictures of pages as text in the log."""
import base64, io, json, os, subprocess, sys, time, urllib.request
from pathlib import Path
from urllib.parse import quote
from PIL import Image
from playwright.sync_api import sync_playwright
root = Path(__file__).parents[1]
server = subprocess.Popen([sys.executable, "app.py"], cwd=root / "backend", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
base = "http://127.0.0.1:5000/"
for _ in range(60):
    try: urllib.request.urlopen(base); break
    except OSError: time.sleep(0.5)
wanted = json.loads((root / ".github" / "shots.json").read_text())
part, parts = map(int, os.environ.get("PART", "1/1").split("/"))
wanted = wanted[part - 1::parts]
INIT = """
Storage.prototype.getItem = new Proxy(Storage.prototype.getItem, {apply: (t, s, a) => /tour|seen/i.test(a[0]) ? '1' : Reflect.apply(t, s, a)});
{ const said = new Map(); window.__said = said;
  const get = HTMLCanvasElement.prototype.getContext;
  HTMLCanvasElement.prototype.getContext = function (...a) { const p = get.apply(this, a); if (a[0] === '2d' && this.isConnected) { const now = said.get(this); if (!now || performance.now() - now.at > 4) said.set(this, {at: performance.now(), list: []}); } return p; };
  const say = CanvasRenderingContext2D.prototype.fillText;
  CanvasRenderingContext2D.prototype.fillText = function (t, x, y, ...r) {
    const now = said.get(this.canvas); if (now && this.canvas.isConnected) { const m = this.measureText(t), a = this.getTransform(), b = new DOMPoint(x - m.actualBoundingBoxLeft, y - m.actualBoundingBoxAscent).matrixTransform(a), c = new DOMPoint(x + m.actualBoundingBoxRight, y + m.actualBoundingBoxDescent).matrixTransform(a); const s = devicePixelRatio > 2 ? 2 : devicePixelRatio; now.at = performance.now(); now.list.push([String(t), b.x / s, b.y / s, c.x / s, c.y / s]); }
    return say.call(this, t, x, y, ...r); };
}
"""
CHECK = """() => {
  const out = [], hit = (a, b) => Math.min(a[3], b[3]) - Math.max(a[1], b[1]) > 1.5 && Math.min(a[4], b[4]) - Math.max(a[2], b[2]) > 1.5;
  const group = (name, list, w, h) => { let n = 0, off = []; const pairs = [];
    list.forEach((a, i) => { if (w && (a[1] < -1 || a[2] < -1 || a[3] > w + 1 || a[4] > h + 1)) off.push(a[0]); for (let j = 0; j < i; j++) if (hit(a, list[j])) { n++; if (pairs.length < 6) pairs.push(list[j][0].slice(0, 30) + ' x ' + a[0].slice(0, 30)); } });
    if (n) out.push(name + ' overlap ' + n + ': ' + pairs.join(' | ')); if (off.length) out.push(name + ' outside ' + off.length + ': ' + off.slice(0, 6).join(' | ')); };
  for (const [c, {list}] of window.__said) { const b = c.getBoundingClientRect(); if (b.width > 60 && b.height > 60) {
    group('canvas#' + (c.id || c.parentElement?.id), list, b.width, b.height);
    const player = document.querySelector('#player')?.getBoundingClientRect(), view = [...document.querySelectorAll('#view > *, #depth-scale, #crowd, #fates, #fold-note, #places button, #stages button')].filter((e) => e.checkVisibility()).map((e) => e.getBoundingClientRect());
    if (c.id) for (const [t, x0, y0, x1, y1] of list) for (const [who, r] of [['player', player], ...view.map((v) => ['view', v])]) if (r && Math.min(x1 + b.left, r.right) - Math.max(x0 + b.left, r.left) > 1 && Math.min(y1 + b.top, r.bottom) - Math.max(y0 + b.top, r.top) > 1) out.push('under ' + who + ': ' + t);
  } }
  for (const s of document.querySelectorAll('svg.plot')) { if (!s.checkVisibility()) continue; const b = s.getBoundingClientRect(); group('svg#' + s.id, [...s.querySelectorAll('text')].filter((t) => !t.closest('.tip')).map((t) => { const r = t.getBoundingClientRect(); return [t.textContent, r.left - b.left, r.top - b.top + 2, r.right - b.left, r.bottom - b.top - 2]; }), b.width, b.height); }
  const labels = [...document.querySelectorAll('#labels span')].filter((e) => e.checkVisibility() && e.textContent).map((e) => { const r = e.getBoundingClientRect(); return [e.textContent, r.left, r.top + 2, r.right, r.bottom - 2]; }); if (labels.length) group('labels', labels);
  for (const e of document.querySelectorAll('button, dd, dt, h1, h2, strong, span, select, small')) if (e.checkVisibility() && e.scrollWidth > e.clientWidth + 1 && e.clientWidth > 0 && getComputedStyle(e).overflow === 'hidden') out.push('cut: ' + e.textContent.slice(0, 40));
  const wide = document.documentElement.scrollWidth - document.documentElement.clientWidth; if (wide > 0) { const w = document.documentElement.clientWidth; out.push('page too wide by ' + wide + ': ' + [...document.querySelectorAll('body *')].filter((e) => e.checkVisibility() && e.getBoundingClientRect().right > w + 1).slice(0, 60).filter((e) => { for (let p = e.parentElement; p; p = p.parentElement) if (p !== document.body && /auto|hidden|scroll/.test(getComputedStyle(p).overflowX)) return false; return true; }).slice(0, 8).map((e) => e.tagName + '#' + e.id + '.' + e.className + ' ' + Math.round(e.getBoundingClientRect().right)).join(' | ')); }
  return out; }"""
def keep(name, raw, most, quality=74):
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    image.thumbnail((most, 4000)); out = io.BytesIO(); image.save(out, "WEBP", quality=quality)
    text = base64.b64encode(out.getvalue()).decode()
    print("SHOT", name, image.size, len(text))
    for k in range(0, len(text), 20000): print("PART", name, text[k:k + 20000])
TO = "(part) => { const t = document.querySelector('#time'); if (!t) return; if (t.max > 1) t.step = 1; t.value = t.max * part; t.dispatchEvent(new Event('input')); }"
with sync_playwright() as p:
    browser = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
    for one in wanted:
        try:
            phone = one["w"] < 500
            page = browser.new_page(viewport={"width": one["w"], "height": one["h"]}, is_mobile=phone, has_touch=phone, device_scale_factor=one.get("sharp", 1))
            page.on("pageerror", lambda e: print("ERROR", one["name"], e))
            page.add_init_script(INIT)
            page.goto(base + one["url"] + ("#" + quote(json.dumps(one["plan"])) if one.get("plan") else ""))
            page.wait_for_timeout(1200)
            page.wait_for_function("!document.body.hasAttribute('aria-busy')", timeout=90000)
            if one.get("example"):
                page.get_by_label("Examples").select_option(label=one["example"]); page.wait_for_timeout(400)
                page.wait_for_function("!document.body.hasAttribute('aria-busy')", timeout=90000)
            page.wait_for_timeout(one.get("wait", 900))
            for js in one.get("js", []): page.evaluate(js); page.wait_for_timeout(1200)
            for k, at in enumerate(one.get("parts", [1])):
                if at is not None: page.evaluate(TO, at)
                page.wait_for_timeout(one.get("settle", 500))
                for bad in page.evaluate(CHECK): print("CHECK", one["name"], at, bad[:260])
                small = k and not one.get("whole")
                raw = page.locator(one.get("only", "#stage")).screenshot() if small or one.get("only") else page.screenshot(full_page=one.get("full", False))
                keep(f"{one['name']}-{k}", raw, one.get("max", 1440))
            page.close()
        except Exception as e:
            print("ERROR", one["name"], str(e)[:300].replace("\n", " "))
    browser.close()
server.terminate()
