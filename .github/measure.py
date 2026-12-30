"""Scratch: how long somebody waits on every page, in a real browser. Not for main."""
import json, os, re, sys, threading, time, platform, functools, subprocess
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from playwright.sync_api import sync_playwright
MODE=os.environ.get("MODE","site"); PROFILE=os.environ.get("PROFILE")=="1"
class Q(SimpleHTTPRequestHandler):
    def log_message(self,*a): pass
if MODE=="site":
    os.environ.setdefault('SITE','site'); srv=ThreadingHTTPServer(("127.0.0.1",0),functools.partial(Q,directory=os.environ["SITE"])); threading.Thread(target=srv.serve_forever,daemon=True).start()
    base=f"http://127.0.0.1:{srv.server_port}/"
else:
    from urllib.request import urlopen
    pr=subprocess.Popen([sys.executable,"app.py","--quiet","--port","5057"],cwd="backend",stdout=subprocess.DEVNULL); base="http://127.0.0.1:5057/"
    for _ in range(200):
        try: urlopen(base+"health",timeout=1); break
        except Exception: time.sleep(.2)
if MODE=="site" and PROFILE:
    import zipfile
    zin=zipfile.ZipFile(os.environ["SITE"]+"/backend.zip"); items=[(i,zin.read(i)) for i in zin.infolist()]; zin.close()
    with zipfile.ZipFile(os.environ["SITE"]+"/backend.zip","w",zipfile.ZIP_DEFLATED) as z:
        for i,d in items: z.writestr("bridge0.py" if i.filename=="bridge.py" else i.filename,d)
        z.writestr("bridge.py",'''
import json,cProfile,pstats,time
from bridge0 import answer as real
P=cProfile.Profile(); T={}
def answer(path,method,body):
    if path=="__profile":
        out=[]
        s=pstats.Stats(P); tot=s.total_tt
        for (f,l,n),(cc,nc,tt,ct,_) in sorted(s.stats.items(),key=lambda kv:-kv[1][2])[:22]:
            out.append([f.split("/")[-1]+":"+str(l)+":"+n,nc,round(tt,3),round(ct,3)])
        return 200,json.dumps([round(tot,2),out,T])
    t=time.perf_counter(); P.enable()
    try: return real(path,method,body)
    finally: P.disable(); T.setdefault(path,[]).append(round(time.perf_counter()-t,3))
''')
src=open("frontend/js/core/pages.js").read()
pages=[p for p in dict.fromkeys(re.findall(r'\["([a-z\-]+\.html[^"]*)"',src)) if not p.startswith("simulations")]
want=os.environ.get("PAGES","").split()
if want: pages=[p for p in pages if any(w in p for w in want)]
k,n=map(int,os.environ.get("PART","0/1").split("/"))
WATCH="""(() => { const t0=performance.timeOrigin; window.__t={}; window.__open=0; window.__last=performance.now(); window.__req=[]; window.__first=0; window.__lab=0;
 const begin=(p)=>{window.__open++; return performance.now();}; const end=(p,at,size)=>{const now=performance.now(); window.__last=now; window.__open--; (window.__t[p]??=[]).push(Math.round(now-at));};
 const Real=Worker; window.Worker=class extends Real{ constructor(...a){ super(...a); const at=new Map(); this.__at=at;
  const post=this.postMessage.bind(this); this.postMessage=(m,...r)=>{ if(m&&m.id){at.set(m.id,[m.path,begin(m.path)]);} return post(m,...r)};
  let free=0; super.addEventListener("message",({data})=>{ const now=performance.now(); 
   if("doing" in data && data.doing===null && !window.__up) window.__up=now;
   if(data.id&&at.has(data.id)){ const [p,s]=at.get(data.id); at.delete(data.id); end(p,Math.max(free,window.__up??0,s)); free=now; } }); } };
 const f=window.fetch; window.fetch=async(u,o)=>{ const p=String(u); const own=!/^https?:|\\.(json|zip|js|wasm|bin)/.test(p); const s=own&&begin(p); try{ const r=await f(u,o); const c=r.clone(); await c.arrayBuffer(); return r;} finally{ if(own) end(p.split("?")[0],s);} };
 const busy=()=>{ if(document.body && !window.__seen && !document.body.hasAttribute("aria-busy") && document.querySelector("#scores strong, #numbers .run, #stage canvas")) {} requestAnimationFrame(busy)}; })()"""
mac=sys.platform=="darwin"
args=["--enable-unsafe-webgpu"] if mac else ["--use-angle=swiftshader","--enable-unsafe-swiftshader"]
sys.path.insert(0,"backend")
SEEN=re.search(r'SEEN = """(.*?)"""',open("backend/tests/browser/test_page.py").read(),re.S).group(1)
with sync_playwright() as p:
    b=p.chromium.launch(channel="chrome",headless=True,args=args); ctx=b.new_context(viewport={"width":1440,"height":900}); ctx.add_init_script(WATCH); ctx.add_init_script(SEEN); ctx.set_default_timeout(300000)
    pg=ctx.new_page(); pg.goto(base+"simulations.html")
    print("ROW",json.dumps(["gpu",MODE,platform.platform(),platform.machine(),b.version,pg.evaluate("""async()=>{ if(!navigator.gpu) return "no navigator.gpu"; const a=await navigator.gpu.requestAdapter(); if(!a) return "no adapter"; const i=a.info; return [i.vendor,i.architecture,i.device,i.description,a.isFallbackAdapter??i.isFallbackAdapter,navigator.hardwareConcurrency]}""")]),flush=True)
    pg.close()
    for page in pages[k::n]:
        pg=ctx.new_page(); err=None; pg.on('console',lambda m: print('CON',m.text[-900:],flush=True) if m.type=='error' or 'loops' in m.text else None)
        try:
            pg.goto(base+page)
            pg.wait_for_function("window.__open===0 && Object.keys(window.__t).length && !document.body.hasAttribute('aria-busy') && performance.now()-window.__last>1500",timeout=240000,polling=100)
        except Exception as e: err=str(e)[:80]
        d=pg.evaluate("({up:window.__up,last:window.__last,t:window.__t})")
        print("ROW",json.dumps([page+" "+os.environ["SITE"],round(d["up"] or 0),round(d["last"]),{a:[len(v),sum(v),max(v)] for a,v in d["t"].items()},err]),flush=True)
        if PROFILE and MODE=="site":
            print("PROF",page,json.dumps(pg.evaluate("async()=>{const {send}=await import(new URL('js/core/transport.js',location.href).href); return (await send('__profile')).json()}")),flush=True)
        pg.close()
    b.close()
if MODE!="site": pr.terminate()
