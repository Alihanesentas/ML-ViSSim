"""Scratch: the lab, the guide, the list and all pages in one look and one size. PART: lab | pages."""
import io, os, re, sys
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright
THEME, SIZE, PART, WHICH = (os.environ[k] for k in ("THEME", "SIZE", "PART", "WHICH"))
S = "http://127.0.0.1:5011/"; OUT = Path(os.environ["OUT"]) / f"{WHICH}-{THEME}-{SIZE}"; OUT.mkdir(parents=True, exist_ok=True)
READY = "document.body && !document.body.hasAttribute('aria-busy') && window.desk?.board.model"
IDLE = "document.body && !document.body.hasAttribute('aria-busy')"
WIDE = SIZE == "1440"
DESK = {
  "start": (1, None, ""), "overview": (0, {"row": [{"column": ["features", {"row": ["data", "predictions"]}]}, {"column": ["maths", "training"]}]}, ""),
  "compare": (2, {"row": ["compare", {"column": ["predictions", "loss"]}]}, "compare"),
  "groups": (2, {"row": [{"column": [["data", {"map": "umap"}], "odd"]}, {"column": ["groups", "maths"]}]}, ""),
  "ready": (2, {"row": [{"column": ["ready", "finder"]}, {"column": ["interval", "data"]}]}, "wait"),
  "basins": (1, {"row": ["basins", "training"]}, "basins"),
  "classes": (5, {"row": [{"column": ["features", "predictions"]}, {"column": ["interval", "data"]}]}, "wait"),
  "draw": (1, {"row": [["draw", {"kind": "curve", "pattern": "wave"}], "features"]}, ""),
  "drawn-classes": (1, {"row": [["draw", {"kind": "classes", "pattern": "moons"}], "predictions"]}, ""),
  "pinn": (14, {"row": ["features", {"column": ["equation", "loss"]}]}, ""),
  "lack": (1, {"row": ["borders", {"column": ["dimensions", "equation"]}]}, "shelf"),
  "search": (1, {"row": ["search"]}, "search"), "experiments": (1, None, "experiments"), "turn": (3, None, "turn"),
}
def quiet(said):
    return lambda m: said.append(m.text[:200]) if m.type == "error" else None
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
    o = dict(viewport=dict(width=1440, height=900)) if WIDE else dict(viewport=dict(width=390, height=844), device_scale_factor=2, has_touch=True, is_mobile=True)
    c = b.new_context(**o); c.set_default_timeout(60000)
    c.add_init_script("localStorage.setItem('intro','seen'); for (const k of ['playground','lab','desk','two-numbers','whole-network','learning-agent']) localStorage.setItem('tour-' + k, 'seen');" + ("localStorage.setItem('theme','light');" if THEME == "light" else ""))
    only = [x for x in os.environ.get("ONLY", "").split(",") if x]
    def shot(q, name, full=False):
        q.mouse.move(2, 2); q.wait_for_timeout(200)
        im = Image.open(io.BytesIO(q.screenshot(full_page=full))).convert("RGB"); im.save(OUT / f"{name}.webp", quality=84)
    def run(name, job):
        if only and name not in only: return
        q = c.new_page(); said = []; q.on("pageerror", lambda e: said.append("PAGEERROR " + str(e)[:300])); q.on("console", quiet(said))
        try: job(q)
        except Exception as e:
            said.append("STOPPED " + str(e)[:300].replace("\n", " ~ "))
            try: shot(q, name + "-stopped")
            except Exception: pass
        over = ""
        try: over = q.evaluate("document.documentElement.scrollWidth > innerWidth + 1 ? document.documentElement.scrollWidth : ''")
        except Exception: pass
        print(WHICH, THEME, SIZE, name, "overflow " + str(over) if over else "", said or "ok", flush=True); q.close()
    def lab(name, number, layout, act):
        def job(q):
            q.goto(S + f"playground.html?example={number}"); q.wait_for_function(READY); q.wait_for_timeout(1200)
            rest = lambda: (q.wait_for_timeout(700), q.wait_for_function(READY), q.wait_for_timeout(900))
            if layout:
                q.evaluate("(l) => { desk.layout = l }", layout); rest()
                if name.startswith("draw"): q.wait_for_timeout(3500)
            if act == "shelf": q.evaluate("document.querySelector('#shelf summary + *') && document.querySelectorAll('#shelf details').forEach((one) => { one.open = /Regression|Classif|Dimens/.test(one.textContent.slice(0, 20)); })"); q.wait_for_timeout(800)
            if act == "wait": q.wait_for_timeout(6000)
            if act == "compare": q.get_by_role("button", name="Run 5-fold cross-validation").click(); q.wait_for_function("/RMSE|misclass/.test(document.querySelector('[data-screen=compare] .said')?.textContent ?? '')", timeout=150000); q.wait_for_timeout(800)
            if act == "basins": q.get_by_role("button", name="Run from a grid of initial weights").click(); q.wait_for_function("/from 625/.test(document.querySelector('[data-screen=basins] .said')?.textContent ?? '')", timeout=150000); q.wait_for_timeout(800)
            if act == "search":
                box = q.locator("[data-screen=search]"); q.evaluate("[...document.querySelectorAll('[data-screen=search] input[type=checkbox]')].slice(0, 2).forEach((_, k) => { const one = document.querySelectorAll('[data-screen=search] input[type=checkbox]')[k === 0 ? 0 : 4]; if (!one.checked) one.click(); })"); q.wait_for_timeout(300); box.locator("select").first.select_option("24"); box.get_by_role("button", name="Run 24 trials").click(); q.wait_for_function("document.querySelector('[data-screen=search] .said').textContent.includes('24 of 24')", timeout=180000); q.wait_for_timeout(700)
            if act == "experiments":
                for l in (0.1, 0.01): q.evaluate("(l) => page.acts.dropLoss({ l2: l })", l); rest()
                q.evaluate("desk.layout = { row: ['experiments'] }"); rest(); pane = q.locator("[data-screen=experiments]").first
                for k in (1, 2, 3): pane.get_by_label(f"Select experiment {k}", exact=True).check()
                q.wait_for_timeout(700)
            if act == "turn":
                q.evaluate("page.go(Math.round(desk.board.last * 0.4))"); q.wait_for_timeout(300); q.evaluate("document.querySelector('#step-in').click()"); rest(); q.evaluate("page.acts.addAlgorithm?.('GradientDescent')"); rest()
            else: q.evaluate("page.go(Math.round(desk.board.last * 0.7))"); q.wait_for_timeout(700)
            if WIDE: return shot(q, name)
            # On a phone every screen is looked at by itself.
            print("PLACES", name, q.evaluate("JSON.stringify({ scroll: [document.documentElement, document.body, document.querySelector('main')].map((e) => [e.scrollTop, e.scrollHeight, e.clientHeight]), view: [visualViewport.offsetTop, visualViewport.height, innerHeight], at: ['body', 'main', '#bench', '#screens', '#timeline'].map((n) => { const b = document.querySelector(n).getBoundingClientRect(); return [n, b.top, b.height, getComputedStyle(document.querySelector(n)).display]; }), focus: document.activeElement.id || document.activeElement.tagName })"), flush=True)
            tabs = q.locator("#screens [data-screen]").evaluate_all("(all) => all.map((one) => one.dataset.screen)")
            for one in dict.fromkeys(tabs):
                q.evaluate("(l) => { desk.layout = { row: [l] } }", one) if len(set(tabs)) > 1 else None
                q.wait_for_timeout(1500 if one not in ("interval", "odd", "groups", "ready", "finder") else 4000); shot(q, f"{name}-{one}")
        run(name, job)
    if PART == "lab":
        for name, (number, layout, act) in DESK.items(): lab(name, number, layout, act)
    else:
        for name, place in (("guide", "guide.html"), ("list", "simulations.html"), ("list-pictures", "simulations.html?view=pictures"), ("descent", "gradient-descent.html"), ("intro", "intro.html")):
            def job(q, name=name, place=place):
                q.goto(S + place); q.wait_for_timeout(2500); shot(q, name)
                if name == "intro":
                    for k in range(1, 10): q.locator("#next").click(); q.wait_for_timeout(5200); shot(q, f"intro-{k}")
                if name in ("guide", "list", "list-pictures"):
                    tall = q.evaluate("document.documentElement.scrollHeight"); 
                    for k in range(1, 5 if WIDE else 7): q.evaluate("(y) => scrollTo(0, y)", k * (880 if WIDE else 820)); q.wait_for_timeout(500); shot(q, f"{name}-{k}")
                    q.evaluate("scrollTo(0, 1e7)"); q.wait_for_timeout(600); shot(q, f"{name}-end")
            run(name, job)
        text = Path("frontend/js/core/pages.js").read_text()
        for address, title in re.findall(r'^    \["([^"]+)", "([^"]+)"', text, re.M):
            if WHICH == "before" or address == "playground.html": continue
            name = re.sub(r"[^a-z0-9]+", "-", address.replace(".html", "").lower()).strip("-")
            def job(q, address=address, name=name):
                q.goto(S + address + ("&" if "?" in address else "?") + "alone"); q.wait_for_function(IDLE); q.wait_for_timeout(1500); shot(q, "page-" + name)
            run(name, job)
    b.close()
