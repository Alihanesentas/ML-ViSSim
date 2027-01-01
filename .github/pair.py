import base64, io, os
from PIL import Image
from playwright.sync_api import sync_playwright
base,name=os.environ["BASE"],os.environ["NAME"]
def shot(q,n):
    raw=io.BytesIO(); Image.open(io.BytesIO(q.screenshot())).save(raw,"webp",quality=88); t=base64.b64encode(raw.getvalue()).decode()
    for i in range(0,len(t),20000): print("PART",f"{name}-{n}.webp",t[i:i+20000])
with sync_playwright() as p:
    b=p.chromium.launch(args=["--use-gl=angle","--use-angle=swiftshader","--enable-unsafe-swiftshader"])
    q=b.new_page(viewport={"width":1440,"height":900}); q.on("pageerror",lambda e:print("ERROR",name,str(e)[:200]))
    q.add_init_script("Storage.prototype.getItem = new Proxy(Storage.prototype.getItem, {apply: (t, s, a) => /tour|seen/i.test(a[0]) ? '1' : Reflect.apply(t, s, a)})")
    q.goto(base+"playground.html"); q.wait_for_function("window.desk?.board.model && !document.body.hasAttribute('aria-busy')",timeout=120000)
    if name=="new": q.select_option("#example","1")
    else:
        for v in q.evaluate("[...document.querySelectorAll('#example option')].map(o=>o.value).filter(Boolean)"):
            q.select_option("#example",v); q.wait_for_timeout(400)
            if "exp(-b" in q.evaluate("document.getElementById('formula').value"): break
        q.wait_for_timeout(5000)
        for box,text in (("rule","2*sin(1.7*x)"),("formula","a*sin(b*x)")):
            q.evaluate("([b,t])=>{const e=document.getElementById(b); e.value=t; e.dispatchEvent(new Event('change',{bubbles:true}))}",[box,text]); q.wait_for_timeout(2500)
    q.wait_for_timeout(4000)
    for k,one in enumerate((["diffusion","training"],)):
        try:
            q.evaluate("(l)=>{desk.layout={row:l,sizes:[3,2]}}",one); q.wait_for_timeout(14000)
            q.evaluate("(n)=>{const f=document.querySelector(`[data-screen=${n}] iframe`)?.contentDocument, t=f?.getElementById('time'); if(t){t.value=t.max; t.dispatchEvent(new Event('input',{bubbles:true}))}}",one[0]); q.wait_for_timeout(2500); shot(q,str(k))
        except Exception as e: print("ERROR",name,str(e)[:300])
    b.close()
