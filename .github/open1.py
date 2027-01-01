import json, os
from playwright.sync_api import sync_playwright
S=os.environ["BASE"]; asked=json.load(open("standalone/opening.json"))
with sync_playwright() as p:
    b=p.chromium.launch(args=["--use-gl=angle","--use-angle=swiftshader","--enable-unsafe-swiftshader"])
    for name in asked:
        q=b.new_page(); q.on("pageerror",lambda e:print("ERROR",str(e)[:300])); q.route("**/worker.js",lambda r:None)
        q.add_init_script("window.sent=[]; const post=Worker.prototype.postMessage; Worker.prototype.postMessage=function(m,...r){ sent.push({path:m.path,body:m.body}); return post.call(this,m,...r); }; localStorage.setItem('intro','1')")
        q.goto(S+name+('' if name.startswith('playground') else ('&' if '?' in name else '?')+'alone'))
        try: q.wait_for_function("!document.body.hasAttribute('aria-busy') && (document.querySelector('#scores strong, #numbers .run, #results td, #off td, #ranking *, #answer *') || window.desk?.board.model)",timeout=12000); print("NOTE",name,"ok",[o["path"] for o in q.evaluate("sent")])
        except Exception as e:
            print("NOTE",name,"WAITS")
            for o in q.evaluate("sent"):
                body=json.loads(o["body"]) if isinstance(o["body"],str) else o["body"]
                for path,known in asked[name]:
                    if path==o["path"] and known and body: print("NOTE  ",path,{k:(known.get(k,"-"),body.get(k,"-")) for k in {*known,*body} if known.get(k,"-")!=body.get(k,"-")})
                if o["path"] not in [a for a,_ in asked[name]]: print("NOTE   not foreseen",o["path"],str(body)[:300])
        q.close()
