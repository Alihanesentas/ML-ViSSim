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
  const wide = document.documentElement.scrollWidth - document.documentElement.clientWidth; if (wide > 0) out.push('page too wide by ' + wide);
  return out; }"""
CONTRAST = """() => {
  const pen = new OffscreenCanvas(1, 1).getContext('2d', { willReadFrequently: true }), rgba = (c) => { pen.clearRect(0, 0, 1, 1); pen.fillStyle = c; pen.fillRect(0, 0, 1, 1); const d = pen.getImageData(0, 0, 1, 1).data; return [d[0], d[1], d[2], d[3] / 255]; };
  const over = (a, b) => [0, 1, 2].map((k) => a[k] * a[3] + b[k] * (1 - a[3]));
  const lum = (c) => { const [r, g, b] = c.map((v) => { v /= 255; return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
  const back = (e) => { if (!e) return [255, 255, 255]; const c = rgba(getComputedStyle(e).backgroundColor); return c[3] > 0.99 ? c.slice(0, 3) : over(c, back(e.parentElement)); };
  const seen = new Map();
  for (const e of document.querySelectorAll('body *')) { if (![...e.childNodes].some((n) => n.nodeType === 3 && n.data.trim()) || !e.checkVisibility({ opacityProperty: true, visibilityProperty: true }) || e.closest('[inert], :disabled')) continue;
    const r = e.getBoundingClientRect(); if (r.width < 2 || r.height < 2) continue; const s = getComputedStyle(e); let a = 1; for (let o = e; o; o = o.parentElement) a *= getComputedStyle(o).opacity;
    const b = back(e), raw = rgba(e.closest('svg') ? s.fill : s.color), f = over([...raw.slice(0, 3), raw[3] * a], b), [hi, lo] = [lum(f), lum(b)].sort((x, y) => y - x), c = (hi + 0.05) / (lo + 0.05);
    const key = (e.closest('[id]')?.id || '') + ' ' + e.tagName + '.' + e.className; if (c < 4.5 && (!seen.has(key) || seen.get(key)[0] > c)) seen.set(key, [c, e.textContent.trim().slice(0, 30)]); }
  return [...seen].map(([k, [c, t]]) => c.toFixed(2) + ' ' + k + ': ' + t); }"""
THUMB = "#view, #player, #places, #company, #tip, #scale, #depth-scale, .step-notes, #stages, #learning, #crowd, #hint, #opinion, #ask, .touch { visibility: hidden !important; } #theme, #labels .covered { }"
def thumb(page, one):
    if not one.get("clip"): page.add_style_tag(content=THUMB); page.wait_for_timeout(700)
    b = page.locator(one.get("only", "#stage")).first.bounding_box() if not one.get("clip") else dict(zip(("x", "y", "width", "height"), one["clip"]))
    top, foot = one.get("trim", [34, 84]) if not one.get("clip") else (0, 0)
    y, high = b["y"] + top, b["height"] - top - foot; wide = min(b["width"], high * 1.6); high = wide / 1.6
    x = b["x"] + (b["width"] - wide) * one.get("side", 0.5); y += (b["height"] - top - foot - high) / 2
    raw = page.screenshot(clip={"x": x, "y": y, "width": wide, "height": high})
    image = Image.open(io.BytesIO(raw)).convert("RGB").resize((640, 400), Image.LANCZOS); out = io.BytesIO(); image.save(out, "PNG"); keep(one["name"], out.getvalue(), 640, 82)
def keep(name, raw, most, quality=74):
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    image.thumbnail((most, 4000)); out = io.BytesIO(); image.save(out, "WEBP", quality=quality)
    text = base64.b64encode(out.getvalue()).decode()
    print("SHOT", name, image.size, len(text))
    for k in range(0, len(text), 20000): print("PART", name, text[k:k + 20000])
TO = "(part) => { const t = document.querySelector('#time'); if (!t) return; if (t.max > 1) t.step = 1; t.value = t.max * part; t.dispatchEvent(new Event('input')); }"
FIND = """([x, y]) => { const c = [...document.querySelectorAll('#surface, .pane canvas')].find((o) => { const b = o.getBoundingClientRect(); return x >= b.left && x < b.right && y >= b.top && y < b.bottom; }), spots = [];
  for (let i = -26; i <= 26; i++) for (let j = -26; j <= 26; j++) spots.push([x + 9 * i, y + 9 * j, i * i + j * j]);
  spots.sort((a, b) => a[2] - b[2]);
  for (const [a, b] of spots) { if (document.elementFromPoint(a, b) !== c) continue; c.dispatchEvent(new PointerEvent('pointermove', { clientX: a, clientY: b, bubbles: true, pointerType: 'mouse' }));
    if (c.classList.contains('on-step')) { const r = c.parentElement.querySelector('.step-dot.hint').getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; } }
  return null; }"""
with sync_playwright() as p:
    browser = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
    for one in wanted:
        try:
            phone = one["w"] < 500
            page = browser.new_page(viewport={"width": one["w"], "height": one["h"]}, is_mobile=phone, has_touch=phone, device_scale_factor=one.get("sharp", 1))
            page.on("pageerror", lambda e: print("ERROR", one["name"], e))
            page.add_init_script(INIT)
            if one.get("theme"): page.add_init_script("try { localStorage.getItem('theme') ?? localStorage.setItem('theme', 'light'); } catch {}")
            page.goto(base + one["url"] + ("#" + quote(json.dumps(one["plan"])) if one.get("plan") else ""))
            page.wait_for_timeout(1200)
            page.wait_for_function("!document.body.hasAttribute('aria-busy')", timeout=90000)
            if one.get("example"):
                page.get_by_label("Examples").select_option(label=one["example"]); page.wait_for_timeout(400)
                page.wait_for_function("!document.body.hasAttribute('aria-busy')", timeout=90000)
            page.wait_for_timeout(one.get("wait", 900))
            if one.get("toggle"): page.locator("#theme").click(); page.wait_for_timeout(1500)
            for js in one.get("js", []): page.evaluate(js); page.wait_for_timeout(1200)
            if one.get("click"):
                b = page.locator(one.get("on", "#surface")).bounding_box(); at = page.evaluate(FIND, [b["x"] + one["click"][0] * b["width"], b["y"] + one["click"][1] * b["height"]]); print("CHECK found", one["name"], at)
                if at: (page.touchscreen.tap if phone else page.mouse.click)(*at)
                page.wait_for_timeout(700); print("CHECK says", one["name"], page.locator(".step-note.on .step-words").all_inner_texts())
            for k, at in enumerate(one.get("parts", [1])):
                if at is not None: page.evaluate(TO, at)
                page.wait_for_timeout(one.get("settle", 500))
                if one.get("thumb"): thumb(page, one); continue
                for bad in page.evaluate(CHECK): print("CHECK", one["name"], at, bad[:260])
                for bad in page.evaluate(CONTRAST): print("CONTRAST", one["name"], bad[:200])
                small = k and not one.get("whole")
                raw = page.locator(one.get("only", "#stage")).screenshot() if small or one.get("only") else page.screenshot(full_page=one.get("full", False))
                keep(f"{one['name']}-{k}", raw, one.get("max", 1440))
            page.close()
        except Exception as e:
            print("ERROR", one["name"], str(e)[:300].replace("\n", " "))
    browser.close()
server.terminate()
