import base64, io, os, math, random
from PIL import Image
from playwright.sync_api import sync_playwright
S=os.environ["BASE"]
def shot(q,n):
    raw=io.BytesIO(); Image.open(io.BytesIO(q.screenshot())).save(raw,"webp",quality=82); t=base64.b64encode(raw.getvalue()).decode()
    for i in range(0,len(t),20000): print("PART",n+".webp",t[i:i+20000])
random.seed(1)
rows=[]
for k in range(240):
    a,b,c=random.uniform(40,180),random.randint(1,5),random.uniform(0,40); rows.append((a,b,c,50+2.1*a+14*b-1.3*c+random.gauss(0,18)))
open("/tmp/homes.csv","w").write("size,rooms,age,price\n"+"\n".join(f"{a:.1f},{b},{c:.1f},{p:.1f}" for a,b,c,p in rows))
with sync_playwright() as p:
    b=p.chromium.launch(args=["--use-gl=angle","--use-angle=swiftshader","--enable-unsafe-swiftshader"]); q=b.new_page(viewport={"width":1440,"height":900}); q.set_default_timeout(20000)
    q.on("pageerror",lambda e:print("ERROR",str(e)[:300])); q.add_init_script("Storage.prototype.getItem = new Proxy(Storage.prototype.getItem, {apply: (t, s, a) => /tour|seen/i.test(a[0]) ? '1' : Reflect.apply(t, s, a)})")
    q.goto(S+"playground.html"); ready=lambda: (q.wait_for_timeout(400),q.wait_for_function("window.desk?.board.model && !document.body.hasAttribute('aria-busy')",timeout=60000),q.wait_for_timeout(2500))
    def step(n,f):
        try: f()
        except Exception as e: print("ERROR",n,str(e)[:500].replace("\n"," ~ "))
        shot(q,n)
    ready(); step("f1",lambda:(q.set_input_files("#file","/tmp/homes.csv"),ready()))
    print("NOTE",q.evaluate("page.state.plan.formula+' | '+JSON.stringify(page.state.plan.data).slice(0,200)+' | '+desk.open.map(o=>o.kind.name+': '+o.said.textContent).join(' | ')"))
    def find(): q.evaluate("desk.layout={row:['search','compare'],sizes:[1,1]}"); q.wait_for_timeout(1000); q.locator(".search .start").click(); q.wait_for_function("desk.open.find(o=>o.kind.name==='search').said.textContent.includes('24 of 24')",timeout=90000)
    step("f2",find)
    def comp():
        q.get_by_role("button",name="Use these values").click(); ready(); c=q.locator("[data-screen=compare]"); print("NOTE buttons",c.get_by_role("button").all_inner_texts()); q.wait_for_timeout(1000)
    step("f3",comp)
    step("f4",lambda:(q.evaluate("desk.layout={row:['interval','predictions'],sizes:[1,1]}"),q.wait_for_timeout(5000),q.get_by_role("tab",name="Experiments").click(),q.wait_for_timeout(600)))
    print("NOTE",q.evaluate("desk.open.map(o=>o.kind.name+': '+o.said.textContent).join(' | ')"))
    b.close()
