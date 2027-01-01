"""What every page asks for when it is opened, answered beforehand.

Without a server a page would have to wait until Python has arrived and has calculated. The first
answers are always the same, so `build.py` lets the backend give them once and puts them beside the
pages, in the folder `first`. The page shows them at once, and Python follows behind it.

The labs all ask in the same way. What the other pages ask is in `opening.json`. After a change to
their usual settings write it anew, with everything in `backend/requirements-browser.txt` installed:

    python standalone/opening.py
"""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

HERE = Path(__file__).resolve().parent
ASKED = HERE / "opening.json"
EXAMPLE = "playground.html?example=1"  # what "Open the lab" in the introduction opens
LARGE = 100_000  # signs. A longer answer gets a file of its own.
# These leave something behind that later requests build on, so Python is asked for them again.
LEAVES = ("generate_data", "configure_model", "define_function", "begin_diffusion")
# The trainings that are over in a first answer: what begins them, and what lets them go on.
TRAINS = {
    "begin_diffusion": "train_diffusion",
    "begin_gan": "train_gan",
    "train_attention": "continue_attention",
}

ALL = {"since": 10**6, "frames": 10**6}  # nothing that was learned before has to be sent again

# Many pages are calculated side by side, so each of them takes one processor.
for library in ("OPENBLAS", "OMP", "MKL", "VECLIB_MAXIMUM"):
    os.environ.setdefault(f"{library}_NUM_THREADS", "1")
sys.path.insert(0, str(HERE.parent / "backend"))


def name_of(page: str) -> str:
    """`lab.html?page=flow` is `lab-flow`. The page finds its answers by the same rule."""
    parts = urlsplit(page)
    return "-".join([Path(parts.path).stem, *(value for _key, value in parse_qsl(parts.query))])


def asked_by_lab(name: str) -> list:
    """What `frontend/js/lab/main.js` asks for: the first method with its usual settings."""
    from labs import LABS
    from labs.lab import Choice

    lab = LABS[name]
    method, first = next(iter(lab.methods.items()))
    plan = {"method": method, "added": []}
    for one in (*lab.settings, *first.settings):
        plan[one.name] = next(iter(one.options)) if isinstance(one, Choice) else one.value
    return [[f"lab_choices/{name}", None], [f"run_lab/{name}", plan]]


def pages() -> dict[str, list]:
    from labs import LABS

    return json.loads(ASKED.read_text("utf-8")) | {
        f"lab.html?page={name}": asked_by_lab(name) for name in LABS
    }


def answers(asked: list) -> list[dict]:
    """The answers of a backend that knows nothing yet, one after the other."""
    from app import create_app

    client, found = create_app().test_client(), []

    def answer(path, body):
        given = client.get(f"/{path}") if body is None else client.post(f"/{path}", json=body)
        if given.status_code != 200:
            raise SystemExit(f"{path} is answered with {given.get_data(as_text=True)}")
        return given.get_json()

    for path, body in asked:
        if path == "check_slope":
            trained = [one["content"] for one in found if one["path"] == "run_playground"]
            body = body | {"at": ends(trained[-1])}
        content = answer(path, body)
        if path in TRAINS:
            state = content["state"]
            while state in ("learning", "running"):
                state = answer(TRAINS[path], {"id": content["id"]} | ALL)["state"]
            content = answer(path, body)
        found.append(
            {"path": path, "body": body, "content": content} | after(path, body, content, answer)
        )
    return found


def ends(trained: dict) -> dict:
    """The last weights of the first algorithm, as the page reads them."""
    from core.packing import unpacked

    names = trained["learned"]
    last = unpacked(trained["runs"][0]["path"])[-len(names) :]
    return dict(zip(names, last.tolist(), strict=True))


def after(path: str, body: dict, content: dict, answer) -> dict:
    """What Python is asked once it has arrived, so that it knows what the page knows."""
    if path == "begin_diffusion":
        return {
            "again": [
                [path, body],
                ["take_diffusion", answer("give_diffusion", {"id": content["id"]})],
            ]
        }
    if path == "train_attention":
        return {"again": [[path, body]], "trains": [TRAINS[path], {"id": content["id"]} | ALL]}
    return {"again": [[path, body]]} if path in LEAVES else {}


def short(value) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def write(folder: str, page: str, asked: list) -> None:
    """One file with the small answers of a page, and one for each large one."""
    name, kept = name_of(page), []
    for k, one in enumerate(answers(asked)):
        text = short(one["content"])
        if len(text) > LARGE:
            file = f"{name}-{k}.json"
            Path(folder, file).write_text(text, "utf-8")
            del one["content"]
            one["file"] = file
        kept.append(one)
    Path(folder, f"{name}.json").write_text(short(kept), "utf-8")


def write_all(folder: Path) -> None:
    folder.mkdir()
    with ProcessPoolExecutor() as pool:
        for work in [
            pool.submit(write, str(folder), page, asked) for page, asked in pages().items()
        ]:
            work.result()


# ---- Finding out what the pages ask

ASKS = """window.asked = []; const plain = window.fetch;
window.fetch = (address, options) => {
  // An address with a host is a file that lies beside the page.
  const body = JSON.parse(options?.body ?? null);
  if (!String(address).includes("://")) asked.push([address.replace(/\\?$/, ""), body]);
  return plain(address, options);
};"""


def without_repeats(asked: list) -> list:
    """Every request once. The ways at the earlier moments of the diffusion have a megabyte each.
    They are for the row of small pictures, which fills up after the large one. The check of the
    lab asks about the last weights, which end in other digits on every processor, so `answers`
    takes those of its own training."""
    kept = []
    for one in asked:
        if one[0] == "check_slope":
            one = [one[0], {name: part for name, part in one[1].items() if name != "at"}]
        if one not in kept and not (one[0] == "walk_diffusion" and one[0] in dict(kept)):
            kept.append(one)
    return kept


def record() -> None:
    """Opens every page twice. The second time its trainings are over, as those beside it."""
    import threading

    from playwright.sync_api import sync_playwright
    from werkzeug.serving import make_server

    from app import create_app

    source = (HERE.parent / "frontend" / "js" / "core" / "pages.js").read_text("utf-8")
    names = [part.split('"')[0] for part in source.split('["')[1:]]
    found = {}
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        listed = [n for n in names if ".html" in n and not n.startswith("lab.html")]
        for page in [*listed, EXAMPLE]:
            server = make_server("127.0.0.1", 0, create_app(), threaded=True)
            threading.Thread(target=server.serve_forever).start()
            # Every page but the lab would open in the lab.
            by_itself = "" if page.startswith("playground") else "?alone"
            for _ in range(2):
                tab = browser.new_page()
                tab.add_init_script(ASKS)
                tab.goto(
                    f"http://127.0.0.1:{server.port}/{page}{by_itself}",
                    wait_until="networkidle",
                    timeout=120_000,
                )
                tab.wait_for_function(
                    "asked.length && !document.body.hasAttribute('aria-busy')", timeout=120_000
                )
                found[page] = without_repeats(tab.evaluate("asked"))
                tab.close()
            server.shutdown()
        browser.close()
    lines = ",\n".join(
        f" {json.dumps(page)}: [\n" + ",\n".join(f"  {short(one)}" for one in asked) + "\n ]"
        for page, asked in found.items()
    )
    ASKED.write_text(f"{{\n{lines}\n}}\n", "utf-8")


if __name__ == "__main__":
    record()
