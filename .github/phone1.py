"""Scratch: the lab on a phone as it is now. BASE is the address, WHICH the size."""
import base64, io, os, time
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright
S = os.environ["BASE"]; W = os.environ["WHICH"]; w, h, sh = {"360": (360, 656, 800), "412": (412, 771, 915)}[W]
def shot(page, name, full=False):
    im = Image.open(io.BytesIO(page.screenshot(full_page=full))).convert("RGB"); im = im.resize((im.width * 2 // 3, im.height * 2 // 3)); o = io.BytesIO(); im.save(o, "WEBP", quality=85); t = base64.b64encode(o.getvalue()).decode()
    for k in range(0, len(t), 20000): print("PART", f"{W}-{name}.webp", t[k:k + 20000])
say = lambda *a: print("NOTE", W, *a)
READY = "!document.body.hasAttribute('aria-busy') && window.desk?.board.model"
Path("/tmp/evler.csv").write_text("alan,oda,yas,fiyat\n" + "\n".join(f"{40 + 7 * k % 90},{1 + k % 4},{k * 13 % 50},{100 + 3 * (40 + 7 * k % 90) - k * 13 % 50}" for k in range(80)))
SMALL = """[...document.querySelectorAll('button,select,input,a,summary,[role=tab]')].filter(e=>e.checkVisibility()&&e.closest('[inert]')==null).map(e=>[e,e.getBoundingClientRect()]).filter(([e,r])=>r.width&&r.height&&(r.height<40||r.width<40)&&e.type!='radio'&&e.type!='range').map(([e,r])=>(e.id||e.getAttribute('aria-label')||e.textContent.trim().slice(0,20))+' '+Math.round(r.width)+'x'+Math.round(r.height))"""
TINY = """(()=>{const f={};const t=document.createTreeWalker(document.body,4);while(t.nextNode()){const e=t.currentNode.parentElement;if(!t.currentNode.data.trim()||!e.checkVisibility())continue;const s=parseFloat(getComputedStyle(e).fontSize);if(s<13)f[s]=(f[s]||0)+1}return JSON.stringify(f)})()"""
def step(name, act):
    try: act()
    except Exception as e: print("ERROR", W, name, str(e)[:400].replace("\n", " ~ "))
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
    def fresh(theme="dark"):
        c = b.new_context(viewport={"width": w, "height": h}, screen={"width": w, "height": sh}, device_scale_factor=3, is_mobile=True, has_touch=True, user_agent=p.devices["Pixel 7"]["user_agent"], color_scheme=theme)
        page = c.new_page(); page.set_default_timeout(15000); page.on("pageerror", lambda e: print("ERROR page", str(e)[:300]))
        if theme == "light": c.add_init_script("localStorage.setItem('theme','light')")
        return page
    page = fresh()
    def look(q, name): shot(q, name)
    def opening():
        page.goto(S + "playground.html"); page.wait_for_function(READY); page.wait_for_timeout(2000); shot(page, "1-open")
        say("window", page.evaluate("[document.documentElement.scrollWidth, innerWidth, document.documentElement.scrollHeight, innerHeight]")); say("small", page.evaluate(SMALL)); say("tiny", page.evaluate(TINY))
    def names(): 
        for n in ("Math", "Training"): page.get_by_role("tab", name=n, exact=True).tap(); page.wait_for_timeout(1200); shot(page, "2-" + n.lower()); say("small", n, page.evaluate(SMALL)); say("tiny", page.evaluate(TINY))
    def playing(): page.tap("#play"); page.wait_for_timeout(2500); shot(page, "3-playing"); page.tap("#play")
    def panels():
        for n in ("Settings", "Screens", "Log"):
            page.locator("#foot").get_by_role("button", name=n).tap(); page.wait_for_timeout(700); shot(page, "4-" + n.lower()); say("small", n, page.evaluate(SMALL)); say("tiny", page.evaluate(TINY))
        c = page.context.new_cdp_session(page); g = page.locator("#below .grip").bounding_box(); x, y = w / 2, g["y"] + 10
        c.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": x, "y": y}]})
        for k in range(1, 9): c.send("Input.dispatchTouchEvent", {"type": "touchMove", "touchPoints": [{"x": x, "y": y + 18 * k}]})
        c.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []}); page.wait_for_timeout(500); say("pulled down, open now:", page.evaluate("JSON.stringify(document.body.dataset)"))
        page.locator("#foot").get_by_role("button", name="Settings").tap(); page.locator("#data-part legend button:not(.info)").tap(); page.wait_for_timeout(500); shot(page, "4-data"); page.locator("#data-part legend button:not(.info)").tap(); page.locator("fieldset:has(#walkers) legend button:not(.info)").tap(); page.wait_for_timeout(500); shot(page, "4-training"); page.locator("#foot").get_by_role("button", name="Settings").tap()
    def model(): page.tap("#small-formula"); page.wait_for_timeout(700); shot(page, "5-model"); say("small", page.evaluate(SMALL)); page.tap("#fold")
    def turning():
        c = page.context.new_cdp_session(page); b0 = page.locator("[data-screen=training] canvas").bounding_box(); x, y = b0["x"] + b0["width"] / 2, b0["y"] + b0["height"] / 2; c.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": x, "y": y}]})
        for k in range(1, 9): c.send("Input.dispatchTouchEvent", {"type": "touchMove", "touchPoints": [{"x": x + 10 * k, "y": y - 6 * k}]})
        c.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []}); page.wait_for_timeout(700); shot(page, "6-turned"); say("scrolled", page.evaluate("scrollY"))
    def add():
        page.goto(S + "playground.html"); page.wait_for_function(READY); page.wait_for_timeout(1000); say("in main", page.evaluate("[...document.querySelector('main').children].filter(e=>e.checkVisibility()).map(e=>(e.id||e.className)+' '+Math.round(e.getBoundingClientRect().height)+' '+getComputedStyle(e).position)"), page.evaluate("getComputedStyle(document.querySelector('main')).gridTemplateRows"))
        page.locator("#foot").get_by_role("button", name="Screens").tap(); page.wait_for_timeout(400); page.locator("[data-part='screens 1'] .good").first.tap(); page.wait_for_timeout(2500); shot(page, "7-added")
        page.locator("#foot").get_by_role("button", name="Screens").tap(); page.locator(".find input").fill("q-learning"); page.wait_for_timeout(500); page.locator(".good:visible").first.tap(); page.wait_for_timeout(5000); shot(page, "7-simulation"); say("tabs", page.evaluate("[...document.querySelectorAll('.docktabs [role=tab]')].map(e=>e.textContent).join()"))
    def own():
        page.goto("about:blank"); page.goto(S + "playground.html"); page.wait_for_function(READY); page.set_input_files("#file", "/tmp/evler.csv"); page.wait_for_function("document.querySelector('#file-note').textContent.includes('80')", timeout=120000); page.wait_for_timeout(500); page.wait_for_function(READY, timeout=120000); page.wait_for_timeout(1500); shot(page, "8-table"); say("small", page.evaluate(SMALL)); page.get_by_role("tab", name="Features", exact=True).tap(); page.wait_for_timeout(700); shot(page, "8-features")
    def maze(): page.goto(S + "maze.html"); f = page.wait_for_selector("#screens iframe").content_frame(); f.wait_for_function("!document.body.hasAttribute('aria-busy')", timeout=120000); page.wait_for_timeout(2500); shot(page, "9-maze"); page.get_by_role("button", name="Back to the lab").tap(); page.wait_for_timeout(2500); shot(page, "9-back")
    def light():
        q = fresh("light"); q.goto(S + "playground.html"); q.wait_for_function(READY); q.wait_for_timeout(2000); shot(q, "a-light"); q.get_by_role("tab", name="Training", exact=True).tap(); q.wait_for_timeout(1500); shot(q, "a-light-training"); q.locator("#foot").get_by_role("button", name="Settings").tap(); q.wait_for_timeout(700); shot(q, "a-light-settings")
    def side():
        page = fresh(); page.set_viewport_size({"width": 800, "height": 312}); page.goto(S + "playground.html"); page.wait_for_function(READY); page.wait_for_timeout(1500); shot(page, "b-side"); page.get_by_role("tab", name="Training", exact=True).tap(); page.wait_for_timeout(1500); shot(page, "b-side-training"); page.locator("#foot").get_by_role("button", name="Settings").tap(); page.wait_for_timeout(700); shot(page, "b-side-settings")
    def desk():
        c = b.new_context(viewport={"width": 1440, "height": 900}); q = c.new_page(); q.goto(S + "playground.html"); q.wait_for_function(READY); q.wait_for_timeout(2500); shot(q, "c-desk")
    for one in {"lab": (opening, names, playing, panels, model, turning), "more": (add, own, maze, light, side) + ((desk,) if W == "360" else ())}[os.environ["PART"]]: step(one.__name__, one)
