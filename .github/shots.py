import sys, threading, pathlib, os, time, subprocess
sys.path.insert(0, "PythonBackend")
from werkzeug.serving import make_server
from playwright.sync_api import sync_playwright
from app import create_app
conf = pathlib.Path.home() / ".config/fontconfig"; conf.mkdir(parents=True, exist_ok=True)
(conf / "fonts.conf").write_text('<?xml version="1.0"?><!DOCTYPE fontconfig SYSTEM "fonts.dtd"><fontconfig>' + "".join(f'<match target="pattern"><test name="family"><string>{f}</string></test><edit name="family" mode="assign" binding="strong"><string>Inter</string></edit></match>' for f in ("Avenir Next", "Avenir", "system-ui", "Segoe UI")) + "</fontconfig>")
server = make_server("127.0.0.1", 0, create_app(), threaded=True)
threading.Thread(target=server.serve_forever, daemon=True).start()
at = f"http://127.0.0.1:{server.port}/"
out = pathlib.Path("shots"); out.mkdir(exist_ok=True)
DONE = "!document.body.hasAttribute('aria-busy') && document.querySelector('#numbers .run, #scores strong')"
SEEN = "for (const n of ['two-numbers','whole-network','learning-agent']) localStorage.setItem('tour-'+n,'seen')"
SET = "(s) => { const t = document.getElementById('time'); if (document.getElementById('play').ariaLabel === 'Pause') document.getElementById('play').click(); t.step = 1; t.value = s; t.dispatchEvent(new Event('input')); }"
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
    def new(**o):
        c = b.new_context(**o); c.add_init_script(SEEN); g = c.new_page()
        g.on("pageerror", lambda e: print("ERR", e)); g.on("console", lambda m: print("LOG", m.text) if m.type in ("error", "warning") else None)
        return g
    exec(pathlib.Path(".github/scene.py").read_text())
    b.close()
os._exit(0)
