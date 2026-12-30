"""Scratch: a video of the slides, one screenshot for each frame."""
import subprocess, sys, time, urllib.request, base64
from pathlib import Path
from playwright.sync_api import sync_playwright
root = Path(__file__).parents[1]
server = subprocess.Popen([sys.executable, "app.py", "--quiet"], cwd=root / "backend", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
for _ in range(60):
    try: urllib.request.urlopen("http://127.0.0.1:5000/"); break
    except OSError: time.sleep(0.5)
out = Path("/tmp/frames"); out.mkdir(); n = 0
FRAME = "() => new Promise((d) => requestAnimationFrame(() => requestAnimationFrame(() => requestAnimationFrame(d))))"
with sync_playwright() as p:
    page = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"]).new_page(viewport={"width": 1280, "height": 760})
    page.goto("http://127.0.0.1:5000/slides.html")
    SET = "([k, v]) => { const b = document.querySelector('#slide-' + k + ' input'); b.value = v * b.max; b.dispatchEvent(new Event('input')); }"
    def shot(times=1):
        global n
        raw = page.screenshot(type="jpeg", quality=92)
        for _ in range(times): (out / f"{n:05d}.jpg").write_bytes(raw); n += 1
    for k in range(7):
        page.evaluate("(k) => document.querySelectorAll('footer nav button')[k].click()", k)
        page.wait_for_function("(k) => !document.getElementById('slide-' + k).inert && (k === 6 || !document.querySelector('#slide-' + k + ' .player').hidden)", arg=k, timeout=60000)
        if k < 6:
            page.evaluate(SET, [k, 0]); page.wait_for_timeout(2200); page.evaluate(SET, [k, 0]); page.evaluate(FRAME)
            shot(8)
            many = [110, 80, 60, 60, 50, 60][k]
            for i in range(1, many + 1): page.evaluate(SET, [k, i / many]); page.evaluate(FRAME); shot()
            shot(22)
        else: page.wait_for_timeout(500); shot(40)
server.terminate()
subprocess.run(["ffmpeg", "-loglevel", "error", "-framerate", "20", "-i", "/tmp/frames/%05d.jpg", "-c:v", "libx264", "-crf", "24", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "/tmp/v.mp4"], check=True)
text = base64.b64encode(Path("/tmp/v.mp4").read_bytes()).decode(); print("CHECK VIDEO", n, len(text))
for k in range(0, len(text), 20000): print("PART", "slides.mp4", text[k:k + 20000])
