"""Scratch: four changes of the model in 0.4 s: how long after the last of them its own picture is there. And what one drag of a slider costs."""
import os, statistics
from playwright.sync_api import sync_playwright
base,name=os.environ["BASE"],os.environ["NAME"]
SIX={"row":[{"column":["features","loss"]},{"column":["training","data"]},{"column":["predictions","groups"]}]}
L=["w0 + w1*x1 + w2*x2 + w3*x3 + w4*x1*x2","w0 + w1*x1 + w2*x2 + w3*x3^2","w0 + w1*x1 + w2*x2 + w3*x3 + w5*x1^2"]
N=["h[i] = tanh(sum(j, 1, 10, a[i, j]*x[j]) + b[i])\nsum(i, 1, %d, v[i]*h[i]) + c"%k for k in (7,6,9)]
SC={"three columns":("Linear regression with three columns",L,"w0 + w1*x1 + w2*x2 + w3*x3 + q%d*x2^2"),"network, 500 rows":(None,N,"h[i] = tanh(sum(j, 1, 10, a[i, j]*x[j]) + b[i])\nsum(i, 1, 8, v[i]*h[i]) + q%d")}
GO="""([all,mark,box]) => new Promise((done)=>{ const t=document.getElementById('formula'); let k=0, t0; const look=()=>{ if (desk.board.model?.weights.includes(mark) && !document.body.hasAttribute('aria-busy')) done(performance.now()-t0); else if (performance.now()-t0>60000) done(-1); else requestAnimationFrame(look); };
 const next=()=>{ t.value=all[k++]; t.dispatchEvent(new Event('change',{bubbles:true})); t0=performance.now(); if (k<all.length) setTimeout(next, box); else look(); }; next(); })"""
with sync_playwright() as p:
    b=p.chromium.launch(args=["--use-gl=angle","--use-angle=swiftshader","--enable-unsafe-swiftshader"])
    for scene,(example,few,last) in SC.items():
        q=b.new_page(viewport={"width":1440,"height":900}); q.add_init_script("localStorage.setItem('tour','1')"); q.on("pageerror",lambda e:print("ERROR",name,str(e)[:200]))
        q.goto(base+"playground.html"); q.wait_for_function("window.desk?.board.model && !document.body.hasAttribute('aria-busy')",timeout=120000)
        if example: q.select_option("#example",label=example); q.wait_for_function("desk.board.model.weights.includes('w3') && !document.body.hasAttribute('aria-busy')",timeout=120000)
        q.evaluate("(l)=>{desk.layout=l}",SIX); q.wait_for_timeout(4000)
        for gap in (120,900):
            got=[]
            for n in range(5): got.append(q.evaluate(GO,[[*few,last%(n+1+(gap>500)*10)],"q%d"%(n+1+(gap>500)*10),gap])); q.wait_for_timeout(1200)
            print("ROW",name,scene,f"four changes, {gap} ms apart: after the last",round(statistics.median(got)),[round(v) for v in got])
        q.close()
    b.close()
