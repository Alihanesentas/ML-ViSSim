"""Scratch: how long a fair test takes in a real browser. Not for main."""
import functools, json, os, sys, threading, time, zipfile
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from playwright.sync_api import sync_playwright
class Q(SimpleHTTPRequestHandler):
    def log_message(self, *a): pass
z = zipfile.ZipFile("site/backend.zip"); items = [(i, z.read(i)) for i in z.infolist()]; z.close()
with zipfile.ZipFile("site/backend.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for i, d in items: z.writestr("bridge0.py" if i.filename == "bridge.py" else i.filename, d)
    z.write(".github/bench_in.py", "bench_in.py"); z.write(".github/model_lab.py", "model_lab.py")
    z.writestr("bridge.py", "import json\nfrom bridge0 import answer as real\ndef answer(path, method, body):\n    if path.startswith('__'):\n        import bench_in\n        try: return 200, json.dumps(getattr(bench_in, path[2:])())\n        except ModuleNotFoundError as e: return 0, e.name\n    return real(path, method, body)\n")
srv = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Q, directory="site")); threading.Thread(target=srv.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{srv.server_port}/"; mac = sys.platform == "darwin"
with sync_playwright() as p:
    for engine in [os.environ["ENGINE"]]:
        b = p.webkit.launch() if engine == "webkit" else p.chromium.launch(channel="chrome", args=["--enable-unsafe-webgpu"] if mac else [])
        pg = b.new_page(); pg.set_default_timeout(900000); size = [0]
        pg.on("console", lambda m: print("CON", m.text[-800:]) if m.type == "error" else None)
        pg.goto(base + "simulations.html")
        for what in [os.environ["WHAT"]]:
            t = time.time()
            got = pg.evaluate("async (w) => { const {send} = await import(new URL('js/core/transport.js', location.href).href); const r = await send('__' + w); return r.json(); }", what)
            print("ROW", sys.platform, engine, what, round(time.time() - t, 1))
            for one in got: print("ROW", sys.platform, engine, json.dumps(one), flush=True)
        if engine == "chrome": print("ROW loaded", engine, json.dumps(pg.evaluate("performance.getEntriesByType('resource').map(e=>[e.name.split('/').pop(), e.transferSize])"))[:600])
        b.close()
