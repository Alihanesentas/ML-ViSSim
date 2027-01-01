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
    for scene,(example,few,last) in list(SC.items())[:1]:
        q=b.new_page(viewport={"width":1440,"height":900}); q.add_init_script("localStorage.setItem('tour','1')"); q.add_init_script("""window.log=[]; const real=fetch; window.fetch=async(...a)=>{ const one={path:String(a[0]).split('/').pop(),from:performance.now()}; if(a[1]?.method==='POST') log.push(one); try { const r=await real(...a); one.status=r.status; return r; } catch(e) { one.status='gone'; throw e; } finally { one.to=performance.now(); } };"""); q.on("pageerror",lambda e:print("ERROR",name,str(e)[:200]))
        q.goto(base+"playground.html"); q.wait_for_function("window.desk?.board.model && !document.body.hasAttribute('aria-busy')",timeout=120000)
        if example: q.select_option("#example",label=example); q.wait_for_function("desk.board.model.weights.includes('w3') && !document.body.hasAttribute('aria-busy')",timeout=120000)
        q.evaluate("(l)=>{desk.layout=l}",SIX); q.wait_for_timeout(4000)
        for n in range(3):
            q.evaluate("log.length=0"); t=q.evaluate("performance.now()"); ms=q.evaluate(GO,[[*few,last%(n+1)],"q%d"%(n+1),120])
            print("ROW",name,scene,"after the last",round(ms),q.evaluate("(t)=>log.map(o=>`${o.path} ${Math.round(o.from-t)}-${Math.round(o.to-t)} ${o.status}`).join(', ')",t)); q.wait_for_timeout(1500)
        q.close()
    b.close()
