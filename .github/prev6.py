"""Scratch: the preview as somebody meets it, on a desk and on a phone."""
import base64, io, os, time
from PIL import Image
from playwright.sync_api import sync_playwright
S=os.environ["BASE"]; READY="document.body && !document.body.hasAttribute('aria-busy') && window.desk?.board.model"
say=lambda *a: print("NOTE",*a)
def shot(page,name):
    im=Image.open(io.BytesIO(page.screenshot())).convert("RGB"); o=io.BytesIO(); im.save(o,"WEBP",quality=82); t=base64.b64encode(o.getvalue()).decode()
    for k in range(0,len(t),20000): print("PART",name+".webp",t[k:k+20000])
with sync_playwright() as p:
    b=p.chromium.launch(args=["--use-gl=angle","--use-angle=swiftshader","--enable-unsafe-swiftshader"])
    for kind,h in (("desk",{"viewport":{"width":1440,"height":900}}),("phone",{k:v for k,v in p.devices["Pixel 7"].items() if k!="default_browser_type"})):
        c=b.new_context(**h); page=c.new_page(); page.set_default_timeout(60000)
        page.on("pageerror",lambda e:print("ERROR page",str(e)[:300])); page.on("console",lambda m:print("CON",m.text[:300]) if m.type=="error" else None); page.on("response",lambda r:print("ERROR status",r.status,r.url[:160]) if r.status>=400 else None)
        t=time.time(); page.goto(S+"playground.html?example=1")
        try: page.get_by_role("button",name="Open the page").click(timeout=8000)
        except Exception: say("no page of the host in front")
        t=time.time(); page.wait_for_function(READY,timeout=150000); say(kind,"first picture",round(time.time()-t,1)); page.wait_for_timeout(6000); shot(page,kind+"-1")
        say(kind,page.evaluate("document.querySelector('#small-formula').innerText.replace(/\\s+/g,' ')+' | '+desk.open.map(o=>o.kind.name+': '+o.said.textContent).join(' | ')"))
        if kind=="desk":
            page.evaluate("desk.add('clusters')"); page.wait_for_timeout(25000); shot(page,"desk-2"); say(page.evaluate("desk.open.at(-1).said.textContent")); page.evaluate("page.acts.dropLoss({loss:'abs(p - y)'})"); page.wait_for_timeout(4000); say("other cost",page.evaluate("page.state.result.runs.map(r=>r.cost.at(-1)).join()"))
    c=b.new_context(viewport={"width":1440,"height":900}); page=c.new_page(); page.set_default_timeout(90000); page.on("pageerror",lambda e:print("ERROR page",str(e)[:300]))
    page.goto(S+"playground.html?example=2")
    try: page.get_by_role("button",name="Open the page").click(timeout=8000)
    except Exception: pass
    page.wait_for_function(READY,timeout=150000); page.wait_for_timeout(5000)
    def step(n,f):
        try: say(n,f())
        except Exception as e: print("ERROR",n,str(e)[:300].replace("\n"," ~ "))
        shot(page,n)
    def search():
        page.evaluate("desk.layout={row:['search','training'],sizes:[3,2]}"); page.wait_for_timeout(1500); page.locator(".search .start").click(); page.wait_for_function("desk.open.find(o=>o.kind.name==='search').said.textContent.includes('24 of 24')",timeout=200000); t=page.locator(".search .found").inner_text(); page.get_by_role("button",name="Use these values").click(); page.wait_for_timeout(5000); return t[:200]
    def interval(): page.evaluate("desk.layout={row:['interval','maths'],sizes:[3,2]}"); page.wait_for_function("/holds/.test(desk.open.find(o=>o.kind.name==='interval').said.textContent)",timeout=90000); return page.evaluate("desk.open.find(o=>o.kind.name==='interval').said.textContent")
    def exact(): page.locator("[data-screen=interval] select").nth(1).select_option("exact"); page.wait_for_timeout(15000); return page.evaluate("(o=>o.said.textContent+' '+o.settings.way)(desk.open.find(o=>o.kind.name==='interval'))")
    def runs(): page.get_by_role("tab",name="Experiments").click(); page.wait_for_timeout(700); t=page.locator("#pane-experiments .run-row").count(); page.reload(); page.wait_for_function(READY,timeout=150000); return t, page.evaluate("page.acts.journal.entries.length")
    for n,f in (("v-search",search),("v-interval",interval),("v-exact",exact),("v-runs",runs)): step(n,f)
    b.close()
