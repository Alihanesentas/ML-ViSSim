"""Scratch: how soon there is something to see. Not for main."""
import functools,json,os,threading,time,sys,platform
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from playwright.sync_api import sync_playwright
class Q(SimpleHTTPRequestHandler):
    def log_message(self,*a): pass
sites={}
for s in sys.argv[1:]:
    srv=ThreadingHTTPServer(("127.0.0.1",0),functools.partial(Q,directory=s)); threading.Thread(target=srv.serve_forever,daemon=True).start(); sites[s]=f"http://127.0.0.1:{srv.server_port}/"
sys.path.insert(0,"standalone"); import opening
pages=list(json.load(open("standalone/opening.json")))+["lab.html?page="+n for n in opening.pages() and __import__("labs").NAMES]
k,n=map(int,os.environ.get("PART","0/1").split("/")); pages=pages[k::n]
W="""(()=>{ window.__py=0; const R=Worker; window.Worker=class extends R{constructor(...a){super(...a); window.__py=performance.now();}};
 let was=false; const look=()=>{ const b=document.body; if(b){ if(b.hasAttribute('aria-busy')) was=true; else if(was&&!window.__seen&&document.querySelector('#scores strong, #numbers .run, #results td, #ranking li, #ranking tr, #answer')) window.__seen=performance.now(); } if(!window.__seen) requestAnimationFrame(look); }; look(); })()"""
mac=sys.platform=="darwin"
with sync_playwright() as p:
    b=p.chromium.launch(channel="chrome",headless=True,args=["--enable-unsafe-webgpu"] if mac else ["--use-angle=swiftshader","--enable-unsafe-swiftshader"])
    print("ROW",json.dumps(["host",platform.platform()]),flush=True)
    for page in pages:
        row={}
        for s,base in sites.items():
            ctx=b.new_context(viewport={"width":1440,"height":900}); ctx.add_init_script(W); pg=ctx.new_page(); bad=[]
            pg.on("pageerror",lambda e:bad.append(str(e)[:150])); pg.on("console",lambda m:bad.append(m.text[-300:]) if m.type=="error" or "loops" in m.text else None)
            try:
                pg.goto(base+page); pg.wait_for_function("window.__seen",timeout=90000); 
                if s==list(sites)[-1]: pg.wait_for_timeout(1500)
            except Exception as e: bad.append(str(e)[:120])
            row[s]=pg.evaluate("[Math.round(window.__seen||0),Math.round(window.__py),document.querySelector('#message')?.textContent, !!document.querySelector('#loading')]")+[bad]; ctx.close()
        print("ROW",json.dumps([page,row]),flush=True)
    b.close()
