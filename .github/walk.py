"""Scratch, not for main: opens every example of the guide as a reader does and prints what the page says at its end."""
import json, os, subprocess, sys, time, urllib.request
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote
from playwright.sync_api import sync_playwright
root = Path(__file__).parents[1]; out = []
class R(HTMLParser):
    part = link = None; open = False
    def handle_starttag(self, tag, a):
        a = dict(a)
        if tag == "section": self.part = a["id"]
        elif tag == "ul": self.open = a.get("class") == "open"
        elif tag == "a" and self.open: self.link = [self.part, a["href"], ""]
    def handle_endtag(self, tag):
        if tag == "ul": self.open = False
        if tag == "a" and self.link: out.append(self.link); self.link = None
    def handle_data(self, d):
        if self.link: self.link[2] += d
R().feed((root / "frontend/guide.html").read_text())
part, parts = map(int, os.environ["PART"].split("/")); mine = out[part - 1::parts]
server = subprocess.Popen([sys.executable, "app.py"], cwd=root / "backend", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
base = "http://127.0.0.1:5000/"
for _ in range(60):
    try: urllib.request.urlopen(base); break
    except OSError: time.sleep(0.5)
READY = "(name) => document.querySelector('#example option:checked')?.textContent === name && !document.body.hasAttribute('aria-busy') && !document.querySelector('#stage[inert]')"
SAY = """() => { const t = document.querySelector('#time'); if (t && t.max > 0) { t.value = t.max; t.dispatchEvent(new Event('input')); }
 const text = (s) => [...document.querySelectorAll(s)].filter((e) => e.checkVisibility()).map((e) => e.innerText.replace(/\\s+/g, ' ')).join(' ; ').slice(0, 420);
 return {scores: text('#scores, #numbers'), say: text('#say'), about: text('#about'), message: text('#message'), head: text('.beside h2'), shared: text('.beside .open a'), wide: document.documentElement.scrollWidth - innerWidth}; }"""
with sync_playwright() as p:
    browser = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
    print("LINKS", len(out), len(mine))
    for id, href, name in mine:
        page = browser.new_page(viewport={"width": 1440, "height": 900}); bad = []
        page.on("pageerror", lambda e: bad.append(str(e))); begun = time.time()
        try:
            page.goto(f"{base}{href}{'&' if '?' in href else '?'}guide={id}&open={quote(name)}")
            page.wait_for_function(READY, arg=name, timeout=150000); page.wait_for_timeout(700); took = time.time() - begun
            said = page.evaluate(SAY); page.wait_for_timeout(300); said = page.evaluate(SAY)
        except Exception as e: said, took = {"FAILED": str(e)[:200]}, time.time() - begun
        print("WALK", json.dumps({"id": id, "href": href, "name": name, "took": round(took, 1), "errors": bad, **said}, ensure_ascii=False))
        page.close()
    browser.close()
server.terminate()
