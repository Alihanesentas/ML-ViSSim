"""Scratch: how far Python in the browser is from every first answer."""
import functools,json,math,os,sys,threading,time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from playwright.sync_api import sync_playwright
class Q(SimpleHTTPRequestHandler):
    def log_message(self,*a): pass
srv=ThreadingHTTPServer(("127.0.0.1",0),functools.partial(Q,directory=".")); threading.Thread(target=srv.serve_forever,daemon=True).start(); base=f"http://127.0.0.1:{srv.server_port}/"
sys.path[:0]=["standalone","backend"]; import opening
ASK="""async ([path, body]) => { const way = await import(new URL("js/core/transport.js", location.href).href); const fromPython = way.fromPython ?? way.send;
 return (await fromPython(path, body ? { method: "POST", body: JSON.stringify(body) } : {})).json(); }"""
def far(a,b,at=""):
    if isinstance(a,dict) and isinstance(b,dict):
        if a.keys()!=b.keys(): return [(9e9,at+" keys")]
        return [x for k in a for x in far(a[k],b[k],f"{at}.{k}")]
    if isinstance(a,list) and isinstance(b,list):
        if len(a)!=len(b): return [(9e9,f"{at} len {len(a)} {len(b)}")]
        return [x for k in range(len(a)) for x in far(a[k],b[k],f"{at}[{k}]")]
    if type(a) in (int,float) and type(b) in (int,float):
        if a==b or abs(a-b)<=1e-9: return []
        return [(abs(a-b)/max(abs(a),abs(b)),f"{at} {a} {b}")]
    return [] if a==b else [(8e9,f"{at} {str(a)[:60]} {str(b)[:60]}")]
k,n=map(int,os.environ["PART"].split("/"))
with sync_playwright() as p:
    b=p.chromium.launch(channel="chrome",headless=True); 
    want=os.environ["PAGES"].split()
    names=[n for n in sorted(opening.pages()) if any(n.endswith(w) for w in want)][k::n]
    pgs={}
    for site in ("before","after"):
        pg=b.new_page(); pg.set_default_timeout(200000); pg.goto(base+site+"/simulations.html"); pgs[site]=pg
    for name in names:
        kept=pg.request.get(base+f"after/first/{opening.name_of(name)}.json").json()
        for one in kept:
            if one["path"] in opening.TRAINS: break
            c=one.get("content") or pg.request.get(base+"after/first/"+one["file"]).json(); got={}
            for site,g in pgs.items():
                try: got[site]=g.evaluate(ASK,[one["path"],one["body"]]); d=sorted(far(c,got[site]),reverse=True)
                except Exception as e: d=[(7e9,str(e)[:200])]
                bad=[x for x in d if x[0]>1e-6]
                print("ROW",json.dumps([name,site,one["path"][:30],len(d),len(bad),[f"{x[0]:.1e} {x[1][:80]}" for x in bad[:3]],f"{d[0][0]:.0e}" if d else "same"]),flush=True)
