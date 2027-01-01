"""Scratch: seconds from a change of the model to the first picture and until everything is there, and what was asked for."""
import json, os, statistics, sys, time
from playwright.sync_api import sync_playwright
base, name = os.environ["BASE"], os.environ["NAME"]
INIT = """Storage.prototype.getItem = new Proxy(Storage.prototype.getItem, {apply: (t, s, a) => /tour|seen/i.test(a[0]) ? '1' : Reflect.apply(t, s, a)});
window.asks = []; window.pending = 0; window.last = 0;"""
GO = """([from, to, what]) => new Promise((done) => {
  const t0 = performance.now(), old = desk.board.model; asks.length = 0; let first = 0, quiet = t0;
  const ask = window.hooked;
  if (what === 'formula') { const t = document.getElementById('formula'); t.value = to; t.dispatchEvent(new Event('change', {bubbles: true})); }
  else { page_change(what); }
  const look = () => { const now = performance.now(); if (!first && desk.board.model !== old) first = now - t0; if (pending || document.body.hasAttribute('aria-busy') || [...document.querySelectorAll('iframe')].some((f) => f.contentDocument?.body?.hasAttribute('aria-busy'))) quiet = now;
    if (first && now - quiet > 900) return done({first, all: quiet - t0, asks: asks.map((a) => a.path), twice: asks.length - new Set(asks.map((a) => a.path + a.body)).size}); if (now - t0 > 90000) return done({first, all: -1, asks: asks.map((a) => a.path)}); requestAnimationFrame(look); };
  look(); })"""
HOOK = """() => { /* counted by the routes of the browser */ }"""
SIX = {"row": [{"column": ["features", "loss"]}, {"column": ["training", "data"]}, {"column": ["predictions", "groups"]}]}
LINES = ["w0 + w1*x1 + w2*x2 + w3*x3 + w4*x1*x2", "w0 + w1*x1 + w2*x2 + w3*x3^2", "w0 + w1*x1 + w2*x2 + w3*x3", "w0 + w1*x1 + w2*tanh(w4*x2) + w3*x3", "w0 + w1*x1 + w2*x2 + w3*x3 + w4*x3^2"]
NET = ["h[i] = tanh(sum(j, 1, 10, a[i, j]*x[j]) + b[i])\nsum(i, 1, %d, v[i]*h[i]) + c" % k for k in (7, 6, 9, 5, 8)]
SCENES = {"three columns, start": ("Linear regression with three columns", None, LINES), "three columns, six screens": ("Linear regression with three columns", SIX, LINES), "network, 500 rows, six screens": (None, SIX, NET)}
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
    for scene, (example, layout, MODELS) in SCENES.items():
        q = b.new_page(viewport={"width": 1440, "height": 900}); q.add_init_script(INIT); q.on("pageerror", lambda e: print("ERROR", name, str(e)[:200]))
        # Every question goes through fetch, or through the worker in the version without a server.
        q.add_init_script("""const real = fetch; window.fetch = async (...a) => { const post = a[1]?.method === 'POST'; if (post) { pending++; asks.push({path: a[0].split('/').pop(), body: a[1].body}); } try { return await real(...a); } finally { if (post) pending--; } };
          const send = Worker.prototype.postMessage; Worker.prototype.postMessage = function (m, ...r) { if (m?.method === 'POST') { asks.push({path: m.path, body: m.body}); pending++; if (!this.heard) { this.heard = true; this.addEventListener('message', ({data}) => { if ('id' in data) pending--; }); } } return send.call(this, m, ...r); };""")
        q.goto(base + "playground.html"); q.wait_for_function("window.desk?.board.model && !document.body.hasAttribute('aria-busy')", timeout=120000)
        if example: q.select_option("#example", label=example); q.wait_for_function("desk.board.model.weights.includes('w3') && !document.body.hasAttribute('aria-busy')", timeout=120000)
        else: q.evaluate("(f) => { const t = document.getElementById('formula'); t.value = f; t.dispatchEvent(new Event('change', {bubbles: true})); }", NET[-1].replace("8", "4"))
        if layout: q.evaluate("(l) => { desk.layout = l; }", layout)
        q.wait_for_timeout(6000); q.wait_for_function("!pending", timeout=90000)
        found = []
        for to in MODELS:
            one = q.evaluate(GO, ["", to, "formula"]); found.append(one); q.wait_for_timeout(300)
        mid = lambda k: round(statistics.median(one[k] for one in found))
        print("ROW", name, scene, "first picture ms", mid("first"), "all ms", mid("all"), "asks", [len(one["asks"]) for one in found], "twice", [one.get("twice") for one in found], sorted(set(found[-1]["asks"])))
        # Back to the model before.
        one = q.evaluate(GO, ["", MODELS[-2], "formula"]); print("ROW", name, scene, "back to the model before: first", round(one["first"]), "all", round(one["all"]), one["asks"])
        # Four changes at once: how long until the picture of the last one is there.
        one = q.evaluate("""(all) => new Promise((done) => { const t = document.getElementById('formula'), t0 = performance.now(); let k = 0;
          const next = () => { t.value = all[k++]; t.dispatchEvent(new Event('change', {bubbles: true})); if (k < all.length) setTimeout(next, 120); else { const old = desk.board.model, size = t.value; const look = () => desk.board.model !== old && !document.body.hasAttribute('aria-busy') ? done(performance.now() - t0) : requestAnimationFrame(look); look(); } }; next(); })""", MODELS[:4])
        print("ROW", name, scene, "four changes in 0.4 s: last picture after", round(one))
        q.close()
    b.close()
