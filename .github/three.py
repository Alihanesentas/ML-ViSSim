import base64, io, os, json, zlib
from PIL import Image
from playwright.sync_api import sync_playwright
S=os.environ["BASE"]
def shot(q,n):
    raw=io.BytesIO(); Image.open(io.BytesIO(q.screenshot())).save(raw,"webp",quality=82); t=base64.b64encode(raw.getvalue()).decode()
    for i in range(0,len(t),900): print("PART",n+".webp",t[i:i+900])
with sync_playwright() as p:
    b=p.chromium.launch(args=["--use-gl=angle","--use-angle=swiftshader","--enable-unsafe-swiftshader"])
    def page(**h):
        q=b.new_page(**(h or {"viewport":{"width":1440,"height":900}})); q.on("pageerror",lambda e:print("ERROR",str(e)[:300])); q.add_init_script("localStorage.setItem('tour','1')"); q.goto(S+"playground.html?example=2"); q.wait_for_function("window.desk?.board.model && !document.body.hasAttribute('aria-busy')",timeout=60000); q.wait_for_timeout(2500); return q
    def run(name,f):
        try: f()
        except Exception as e: print("ERROR",name,str(e)[:600].replace("\n"," ~ "))
    def change(q,c): q.evaluate("(c)=>page.acts.dropLoss(c)",c); q.wait_for_timeout(3000)
    def log():
        q=page(); change(q,{"l2":0.1}); change(q,{"formula":"w0 + w1*x1"}); change(q,{"walkers":[{"algorithm":"Adam","settings":{"learning_rate":0.02}}]})
        q.evaluate("page.state.plan.data.validation=0.25; page.acts.dropLoss({})"); q.wait_for_timeout(3000); change(q,{"formula":"w0 + w1*x1 + w2*x2 + w3*x3"})
        q.get_by_role("tab",name="Experiments").click(); q.wait_for_timeout(500); shot(q,"x-tab")
        for k in (4,5): q.locator("#pane-experiments").get_by_label(f"Select experiment {k}",exact=True).check()
        q.wait_for_timeout(300); shot(q,"x-compare"); q.evaluate("desk.layout='experiments'"); q.wait_for_timeout(800)
        for k in (4,5): q.locator("#screens [data-screen=experiments]").get_by_label(f"Select experiment {k}",exact=True).check()
        q.wait_for_timeout(400); shot(q,"x-screen")
        html=q.evaluate("import('/js/playground/journal.js').then(j=>j.asReport(page.acts.journal.entries.slice(-3)))"); r=b.new_page(viewport={"width":1100,"height":1000}); r.set_content(html); shot(r,"x-report")
    def find():
        q=page(); change(q,{"walkers":[{"algorithm":"GradientDescent","settings":{"learning_rate":0.0003}}]}); q.evaluate("desk.layout={row:['search','training'],sizes:[3,2]}"); q.wait_for_timeout(800); shot(q,"s-begin"); q.locator(".search .start").click(); q.wait_for_function("desk.open.find(o=>o.kind.name==='search').said.textContent.includes('24 of 24')",timeout=90000); shot(q,"s-done"); q.get_by_role("button",name="Use these values").click(); q.wait_for_timeout(3000); shot(q,"s-used")
    def sure():
        q=page(); q.select_option("#example","1"); q.wait_for_timeout(3000); q.evaluate("desk.layout={row:['interval','maths'],sizes:[3,2]}"); q.wait_for_timeout(4000); shot(q,"i-sine"); q.select_option("#example","2"); q.wait_for_timeout(5000); q.evaluate("desk.layout={row:['interval','maths'],sizes:[3,2]}"); q.wait_for_timeout(4000); shot(q,"i-line"); q.select_option("#example",label="Logistic regression"); q.wait_for_timeout(5000); q.evaluate("desk.layout={row:['interval','maths'],sizes:[3,2]}"); q.wait_for_timeout(4000); shot(q,"i-classes")
        q.evaluate("document.querySelector('#theme').click()"); q.wait_for_timeout(800); shot(q,"i-light")
    def phone():
        q=page(viewport={"width":390,"height":844},device_scale_factor=2,has_touch=True,is_mobile=True)
        for n in ("search","interval","experiments"): q.evaluate("(n)=>{desk.layout=n}",n); q.wait_for_timeout(3500); shot(q,"m-"+n)
    {"1":lambda:run("log",log),"2":lambda:run("find",find),"3":lambda:(run("sure",sure),run("phone",phone))}[os.environ["PART"]]()
