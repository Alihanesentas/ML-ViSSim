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
        page = c.new_page(); page.set_default_timeout(60000); page.on("pageerror", lambda e: print("ERROR page", str(e)[:300]))
        if theme == "light": c.add_init_script("localStorage.setItem('theme','light')")
        return page
    page = fresh()
    def opening():
        page.goto(S + "playground.html"); page.wait_for_function(READY); page.wait_for_timeout(2500); shot(page, "1-open"); shot(page, "1-whole", True)
        say("height of the page", page.evaluate("document.documentElement.scrollHeight"), "in windows", page.evaluate("(document.documentElement.scrollHeight/innerHeight).toFixed(1)")); say("small", page.evaluate(SMALL)); say("tiny", page.evaluate(TINY))
    def scrolled(): page.evaluate("scrollTo(0, innerHeight*0.9)"); page.wait_for_timeout(800); shot(page, "2-scrolled"); page.evaluate("scrollTo(0, innerHeight*2.2)"); page.wait_for_timeout(800); shot(page, "2-further")
    def playing(): page.locator("[data-screen=training]").first.scroll_into_view_if_needed(); page.click("#play"); page.wait_for_timeout(2500); shot(page, "3-playing"); page.click("#play")
    def plus(): page.evaluate("scrollTo(0,0)"); page.click("#plus"); page.wait_for_timeout(1200); shot(page, "4-plus"); page.keyboard.press("Escape")
    def own():
        page.goto("about:blank"); page.goto(S + "playground.html"); page.wait_for_function(READY); page.set_input_files("#file", "/tmp/evler.csv"); page.wait_for_function("document.querySelector('#file-note').textContent.includes('80')", timeout=120000); page.wait_for_timeout(500); page.wait_for_function(READY, timeout=120000); page.wait_for_timeout(1500); page.evaluate("scrollTo(0,0)"); page.wait_for_timeout(500); shot(page, "5-table"); shot(page, "5-table-whole", True)
    def maze(): page.goto(S + "maze.html"); f = page.wait_for_selector("#screens iframe").content_frame(); f.wait_for_function("!document.body.hasAttribute('aria-busy')", timeout=120000); page.wait_for_timeout(2500); shot(page, "6-maze"); page.get_by_role("button", name="Back to the lab").click(); page.wait_for_timeout(2500); shot(page, "6-maze-in-lab")
    def light():
        q = fresh("light"); q.goto(S + "playground.html"); q.wait_for_function(READY); q.wait_for_timeout(2500); shot(q, "7-light")
    def others():
        page.goto(S + "guide.html"); page.wait_for_timeout(3000); shot(page, "8-guide"); say("guide", page.evaluate("[document.documentElement.scrollWidth, innerWidth, (document.documentElement.scrollHeight/innerHeight).toFixed(1)]"), page.evaluate(SMALL)[:12]); page.evaluate("scrollTo(0, innerHeight*1.5)"); page.wait_for_timeout(1500); shot(page, "8-guide-2"); page.evaluate("scrollTo(0, innerHeight*4)"); page.wait_for_timeout(1500); shot(page, "8-guide-3")
        page.goto(S + "intro.html"); page.wait_for_timeout(4000); shot(page, "9-intro"); n = page.evaluate("[document.documentElement.scrollWidth, innerWidth, document.documentElement.scrollHeight/innerHeight]"); say("intro", n, page.evaluate(SMALL)[:12])
        for k in (1, 2, 3): page.evaluate(f"scrollTo(0, (document.documentElement.scrollHeight-innerHeight)*{k}/3)"); page.wait_for_timeout(2500); shot(page, f"9-intro-{k + 1}")
    for one in (opening, scrolled, playing, plus, own, maze, light, others): step(one.__name__, one)
