"""Build a local, single-file workspace example with esbuild on PATH."""

import base64
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FRONT = HERE.parent / "frontend"


def font(match):
    data = base64.b64encode((FRONT / match[1]).read_bytes()).decode("ascii")
    return f"url(data:font/woff2;base64,{data})"


def replace(file, old, new):
    text = file.read_text()
    assert old in text, old
    file.write_text(text.replace(old, new))


def build():
    with tempfile.TemporaryDirectory() as directory:
        js = Path(directory) / "js"
        shutil.copytree(FRONT / "js", js)
        core = js / "core"
        (core / "transport.js").write_text(
            (HERE / "regression.js").read_text()
            + """
export const WITHIN=false, SILENT="The local example failed.";
export async function send(path,options) {
  const answer=path.startsWith("lab_choices/") ? lab : simulate(JSON.parse(options.body));
  return {ok:true,json:async()=>answer};
}
"""
        )
        (core / "help.js").write_text("")
        replace(core / "pages.js", '?? [null, "Pages"]', '?? [null, "Linear regression"]')
        replace(
            core / "workspace.js",
            "location.assign(url)",
            'location.assign(new URL(url,"https://alihanesentas.github.io/ML-ViSSim/"))',
        )
        replace(core / "workspace-tabs.js", "url.pathname+url.search+url.hash", "url.href")
        replace(
            core / "workspace-tabs.js",
            'url.pathname.startsWith(new URL(".",location.href).pathname)',
            "url.pathname === location.pathname",
        )
        replace(js / "lab/main.js", "], !shared);", "], false);")
        replace(js / "lab/main.js", "  history.replaceState", "  try { history.replaceState")
        replace(
            js / "lab/main.js",
            "tab }))}`);",
            "tab }))}`); } catch { "
            "location.hash=encodeURIComponent(JSON.stringify({...state.plan,tab})); }",
        )
        source = subprocess.check_output(
            [
                os.environ.get("ESBUILD", "esbuild"),
                js / "lab/main.js",
                "--bundle",
                "--format=esm",
                "--charset=utf8",
            ],
            text=True,
        )
    first_frame = subprocess.check_output(["node", HERE / "first-frame.mjs"], text=True)
    source += """
document.querySelector("#first-frame")?.remove();
for(const link of document.querySelectorAll('a[href]')){
  const href=link.getAttribute('href');
  if(/^[a-z-]+\\.html/.test(href)) link.href=new URL(href,"https://alihanesentas.github.io/ML-ViSSim/");
}
"""
    html = (FRONT / "lab.html").read_text().replace("<body>", "<body>" + first_frame)
    css = "".join(
        (FRONT / "css" / (name + ".css")).read_text() for name in ["help", "style", "lab", "look"]
    )
    css = re.sub(r"url\(\.\./(vendor/[^)]+)\)", font, css.replace("@import url(help.css);", ""))
    html = re.sub(r"<link [^>]+>|<script [^>]+></script>", "", html)
    html = html.replace("</head>", "<style>" + css + "</style></head>")
    html = html.replace(
        '<nav class="pages"',
        '<p class="hint">Offline demo · Save a run, change the learning rate, then compare. '
        'Other simulations open the published website.</p><nav class="pages"',
    )
    html = html.replace(
        "</body>",
        '<script type="module">' + source.replace("</script", r"<\/script") + "</script></body>",
    )
    licenses = (
        (HERE.parent / "LICENSE").read_text() + "\n" + (FRONT / "vendor/LICENSE-barlow").read_text()
    )
    html = html.replace("</body>", "<template id='licenses'>" + licenses + "</template></body>")
    Path("ML-ViSSim-Lab.html").write_text(html)


if __name__ == "__main__":
    build()
