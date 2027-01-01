import sys
from pathlib import Path
from playwright.sync_api import sync_playwright
S="https://alihanesentas.github.io/ML-ViSSim/"; Path("shots").mkdir(exist_ok=True)
with sync_playwright() as p:
    b=p.chromium.launch(args=["--use-gl=angle","--use-angle=swiftshader","--enable-unsafe-swiftshader"]); c=b.new_context(viewport=dict(width=1440,height=900))
    for name,place in (("lab","playground.html"),("guide","guide.html"),("list","simulations.html"),("sim","playground.html?show=clusters.html"),("intro","intro.html")):
        q=c.new_page(); said=[]; q.on("pageerror",lambda e:said.append(str(e)[:200])); q.on("response",lambda r:said.append(f"{r.status} {r.url}") if r.status>=400 else None)
        q.goto(S+place,timeout=90000); go=q.get_by_text("Open the page",exact=True)
        if go.count(): go.first.click(); q.wait_for_timeout(2500)
        q.wait_for_function("!document.body.hasAttribute('aria-busy')",timeout=90000); q.wait_for_timeout(6000); q.screenshot(path=f"shots/{name}.png");
        if name=="list": print("VERSION", q.evaluate("document.body.textContent.match(/Version [0-9.]+/)[0]"),flush=True)
        if name=="lab": print("DRAG", q.evaluate("(() => { const all=[...document.querySelectorAll('#shelf .good')]; return [all.length, all.filter((o)=>o.disabled).length, all.filter((o)=>o.lack?.textContent).map((o)=>o.kind.name).join()] })()"),flush=True)
        print("OPEN",name,q.title(),said or "ok",flush=True); q.close()
