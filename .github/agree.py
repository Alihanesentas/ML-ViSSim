"""Scratch: how far Python in the browser is from every first answer."""
import functools,json,math,os,sys,threading,time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from playwright.sync_api import sync_playwright
class Q(SimpleHTTPRequestHandler):
    def log_message(self,*a): pass
srv=ThreadingHTTPServer(("127.0.0.1",0),functools.partial(Q,directory="after")); threading.Thread(target=srv.serve_forever,daemon=True).start(); base=f"http://127.0.0.1:{srv.server_port}/"
sys.path[:0]=["standalone","backend"]; import opening
ASK="""async ([path, body]) => { const { fromPython } = await import(new URL("js/core/transport.js", location.href).href);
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
    b=p.chromium.launch(channel="chrome",headless=True); pg=b.new_page(); pg.set_default_timeout(200000); pg.on("console",lambda m: print("CON",m.text[-300:]) if "loops" in m.text else None); pg.goto(base+"simulations.html")
    for name in sorted(opening.pages())[k::n]:
        kept=pg.request.get(base+f"first/{opening.name_of(name)}.json").json()
        for one in kept:
            if one["path"] in opening.TRAINS: break
            c=one.get("content") or pg.request.get(base+"first/"+one["file"]).json()
            t=time.time()
            try: d=sorted(far(c,pg.evaluate(ASK,[one["path"],one["body"]])),reverse=True)
            except Exception as e: d=[(7e9,str(e)[:200])]
            bad=[x for x in d if x[0]>1e-6]
            print("ROW",json.dumps([name,one["path"][:40],len(d),len(bad),[f"{x[0]:.1e} {x[1]}" for x in bad[:4]],f"{d[0][0]:.0e}" if d else "same"]),flush=True)
