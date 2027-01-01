"""The version without a server: the same backend, running in the visitor's own browser.

It loads Python from the internet, so these tests need it too. SITE_BROWSER chooses the browser.
"""

import functools
import json
import math
import os
import subprocess
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, urljoin

import numpy as np
import pytest
from playwright.sync_api import TimeoutError, expect, sync_playwright
from test_page import SEEN, alone, inside

from app import create_app
from core.errors import InvalidInput
from core.packing import unpacked
from labs import LABS
from services.borders.border_steps import METHODS

BUILD = Path(__file__).resolve().parents[3] / "standalone" / "build.py"
sys.path.insert(0, str(BUILD.parent))
import opening  # noqa: E402

ASK_PYTHON = """async ([path, body]) => {
    const { fromPython } = await import(new URL("js/core/transport.js", location.href).href);
    const options = body && { method: "POST", body: JSON.stringify(body) };
    return (await fromPython(path, options ?? {})).json();
}"""
# These trainings and searches make much of the last digit of a number, so a browser has never ended
# where a server ends. Only the form of their answers can be compared.
SENSITIVE = {
    "borders.html",
    "physics.html",
    "playground.html",
    "playground.html?goal=solve",
    *(f"lab.html?page={name}" for name in "ants curves dimensions family front making".split()),
}
# The first page has to load Python. A slow computer takes its time.
PATIENCE = 120_000


class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    """The site in a folder below the address, as on GitHub Pages."""
    root = tmp_path_factory.mktemp("host")
    subprocess.run([sys.executable, BUILD, root / "ml-vissim"], check=True)
    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=root))
    threading.Thread(target=server.serve_forever).start()
    yield f"http://127.0.0.1:{server.server_port}/ml-vissim/"
    server.shutdown()
    server.server_close()


@pytest.fixture(scope="module")
def visitor():
    name = os.environ.get("SITE_BROWSER", "chromium")
    drawing = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
    with sync_playwright() as playwright:
        browser = getattr(playwright, name).launch(args=drawing if name == "chromium" else [])
        # One visitor for all tests, so that the packages are loaded only once.
        visitor = browser.new_context(viewport={"width": 1440, "height": 900})
        visitor.set_default_timeout(PATIENCE)
        visitor.add_init_script(SEEN)
        yield visitor
        browser.close()


@pytest.fixture
def page(visitor):
    page = visitor.new_page()
    problems = []
    page.on("pageerror", lambda error: problems.append(str(error)))
    yield page
    page.close()
    assert not problems


def ready(page):
    try:
        page.wait_for_function(
            "!document.body.hasAttribute('aria-busy') && document.querySelector('#numbers .run')"
        )
    except TimeoutError as late:
        shown = page.evaluate("document.querySelector('#loading')?.innerText ?? 'nothing'")
        raise AssertionError(f"The page is not ready. It says: {shown}") from late


def ask(page, path, body=None):
    """One request to Python inside the page, also if the answer lies beside it."""
    options = {"method": "POST", "body": json.dumps(body)} if body is not None else {}
    status, content = page.evaluate(
        """async ([path, options]) => {
            const way = await import(new URL("js/core/transport.js", location.href).href);
            const answer = await way.fromPython(path, options);
            return [answer.status, await answer.json()];
        }""",
        [path, options],
    )
    return status, content


def without_first_answers(page):
    """A page that finds nothing beside it waits for Python, as after any change of its settings."""
    page.route("**/first/*", lambda route: route.fulfill(status=404))


def same(a, b, close=1e-6, least=1e-9):
    """Whether two answers agree. Other processors round differently in the last digits."""
    if isinstance(a, dict):
        # The equations of a step are sent with more digits than a picture, so the last ones of a
        # long training are seen there.
        rough = {"math": (1e-3, 1e-3)}
        return a.keys() == b.keys() and all(
            same(a[key], b[key], *rough.get(key, (close, least))) for key in a
        )
    if isinstance(a, list):
        alike = functools.partial(same, close=close, least=least)
        return len(a) == len(b) and all(map(alike, a, b))
    if isinstance(a, float) or isinstance(b, float):
        alike = math.isclose(a, b, rel_tol=close, abs_tol=least)
    else:
        alike = a == b or (isinstance(a, str) and isinstance(b, str) and near(a, b, close, least))
    if not alike:
        print("Here they differ:", a, b)
    return alike


def near(a, b, close, least):
    """Whether two texts of packed numbers agree, as places of particles are sent."""
    try:
        one, other = unpacked(a), unpacked(b)
    except (InvalidInput, ValueError):
        return False
    alike = {"rtol": close, "atol": least, "equal_nan": True}
    return one.size == other.size > 0 and bool(np.allclose(one, other, **alike))


def test_the_first_page_works_without_a_server(page, site):
    without_first_answers(page)
    page.goto(alone(site))
    expect(page.locator("#loading")).to_contain_text("There is no server")
    page.wait_for_function("document.querySelector('#loading progress')?.value > 0.9", polling=20)
    ready(page)
    expect(page.locator("#loading")).to_have_count(0)
    expect(page.locator("#now")).to_have_text("300 of 300")
    expect(page.locator("#message")).to_be_empty()


def test_a_download_that_is_stuck_begins_again(page, site):
    # The first worker never says a word, like one whose download has stopped.
    page.add_init_script(
        """const Real = Worker;
        window.started = 0;
        window.Worker = class extends Real {
            constructor(address, options) {
                super(started++ ? address : "data:text/javascript,", options);
            }
        };"""
    )
    page.clock.install()
    without_first_answers(page)
    page.goto(alone(site))
    expect(page.locator("#loading")).to_contain_text("Loading Python …")
    # Time also goes by on its own, so there is some room below the limit of 40 seconds.
    page.clock.fast_forward(20_000)
    assert page.evaluate("started") == 1
    page.clock.fast_forward(21_000)
    assert page.evaluate("started") == 2
    ready(page)
    expect(page.locator("#message")).to_be_empty()
    # It runs now, and a long silence is no reason to stop it.
    page.clock.fast_forward(1_000_000)
    assert page.evaluate("started") == 2


def test_every_page_opens_before_python_is_there(visitor, page, site):
    """What a page asks first lies beside it. Python never comes here, so nobody else answers."""
    page.route("**/worker.js", lambda route: None)
    for name in opening.pages():
        # The lab is a page of its own, and every other one opens in it.
        page.goto(site + name if name.startswith("playground") else alone(site + name))
        page.wait_for_function(
            "!document.body.hasAttribute('aria-busy') && (document.querySelector('#scores strong,"
            " #numbers .run, #results td, #off td, #ranking *, #answer *')"
            " || window.desk?.board.model)",
            timeout=20_000,
        )
        expect(page.locator("#message")).to_be_empty()
        expect(page.locator("#loading")).to_have_count(0)


@pytest.mark.parametrize("part", range(6))
def test_python_agrees_with_the_first_answers(page, site, part):
    page.goto(f"{site}simulations.html")
    for name in sorted(opening.pages())[part::6]:
        folder = urljoin(site, "first/")
        kept = page.request.get(f"{folder}{opening.name_of(name)}.json").json()
        for one in kept:
            if one["path"] in opening.TRAINS:
                break  # These have tests of their own.
            content = one.get("content") or page.request.get(folder + one["file"]).json()
            found = page.evaluate(ASK_PYTHON, [one["path"], one["body"]])
            if one["path"] == "catalog":  # Pages before this one have made data of their own.
                found["datasets"] = found["datasets"][:1]
            if name in SENSITIVE:
                assert content.keys() == found.keys(), (name, found)
                continue
            # Many numbers are sent with four decimals, and the last of them may round differently.
            assert same(content, found, 1e-6, 1.1e-4), (name, one["path"])


WALK = {
    "model": "linear_regression",
    "data_id": "default_data",
    "algorithm": "Adam",
    "start": [4.0, -6.0],
    "hyperparameters": {},
}


OWN = {
    "formula": "a + b*x",
    "loss": "(p - y)^2",
    "walkers": [{"algorithm": "LBFGS", "settings": {}}],
    "data": {"formula": "1 + 2*x", "rows": 60, "validation": 0.2},
    "steps": 20,
}


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("catalog", None),
        ("network_choices", None),
        ("made_up_function?seed=3", None),
        ("data?data_id=default_data", None),
        ("cost_grid?model=linear_regression&data_id=default_data&resolution=40", None),
        ("analyze?model=curve_regression&data_id=default_data", None),
        ("run_simulation", WALK),
        ("try_starts", WALK),
        ("search_learning_rate", WALK),
        ("slices", WALK | {"model": "neuron", "places": [[4.0, -6.0], [0.5, 1.0]]}),
        ("read_rule", {"rule": "w - a g"}),
        ("group_choices", None),
        ("find_groups", {"groups": 3, "surface": True, "rows": 100}),
        ("find_groups", {"method": "mixture", "groups": 3, "most": 20, "rows": 100}),
        ("find_groups", {"method": "density", "kind": "moons"}),
        ("try_group_starts", {"groups": 3}),
        ("score_groups", {"groups": 3}),
        ("diffusion_choices", None),
        ("begin_diffusion", {"shape": "text", "text": "HI"}),
        ("gan_choices", None),
        ("train_algorithms", {"epochs": 10, "layers": [4]}),
        ("attention_choices", None),
        ("read_rule", {"rule": "theta -= lr * grad", "settings": {"lr": 0.2}}),
        (
            "read_function",
            {
                "formula": "log(w_0) + tahn x",
                "loss": "(pred - y)^2",
                "parameters": {"tahn": 2.5},
                "window": {"w0": [-1, 1], "w1": [-1, 1]},
            },
        ),
        ("train_network", {"epochs": 20}),
        ("train_splits", {"epochs": 20, "layers": [6]}),
        ("maze_choices", None),
        ("train_agent", {"rules": ["q", "sarsa", "expected"], "slip": 0.1, "episodes": 100}),
        ("run_simulation", WALK | {"start": "here"}),
        ("search_hyperparameter", {"model": "decision_tree", "data_id": "default_data"}),
        ("search_trial", OWN | {"test": {"folds": 5, "rounds": 1, "starts": 1}}),
        ("interval", OWN | {"level": 0.9, "held": {}}),
        ("interval", OWN | {"level": 0.9, "held": {}, "way": "exact"}),
    ],
)
def test_the_answers_are_those_of_the_server(page, site, path, body):
    page.goto(alone(site))
    ready(page)
    client = create_app().test_client()
    right = client.get(path) if body is None else client.post(path, json=body)
    status, content = ask(page, path, body)
    assert status == right.status_code
    expected = right.get_json()
    if path == "catalog":  # The page has made a dataset of its own by now.
        content["datasets"] = content["datasets"][:1]
    assert same(content, expected)


def test_a_formula_that_is_too_deep_does_no_harm(page, site):
    page.goto(alone(site))
    ready(page)
    window = {"w0": [-1, 1], "w1": [-1, 1]}
    for deep in ("(" * 190 + "w0" + ")" * 190, "-" * 380 + "w0", "sin(" * 78 + "w0" + ")" * 78):
        status, _ = ask(page, "define_function", {"formula": deep, "window": window})
        assert status in (200, 400)
        status, content = ask(page, "health")
        assert (status, content) == (200, {"status": "ready"})


def test_large_packages_come_when_they_are_needed(page, site):
    loaded = []
    page.on("request", lambda request: loaded.append(request.url))
    page.goto(alone(site))
    ready(page)
    assert not any("scipy" in url or "scikit" in url for url in loaded)
    page.select_option("#model", "network")
    ready(page)
    expect(page.locator("#formula")).to_contain_text("three trainings")
    expect(page.locator("#loading")).to_have_count(0)


def test_every_example_opens(page, site):
    page.goto(alone(site))
    ready(page)
    for option in page.locator("#example option:not([disabled])").all():
        page.select_option("#example", option.get_attribute("value"))
        ready(page)
        expect(page.locator("#message.bad")).to_have_count(0)


def test_the_page_of_the_whole_network(page, site):
    page.goto(alone(site))
    page.locator(".pages > details > summary").click()
    page.locator(".pages details summary", has_text="Neural networks").click()
    page.get_by_role("link", name="Neural network (MLP)").click()
    # The lab opens it, and both ask the same Python.
    shown = inside(page)
    shown.wait_for_function(
        "!document.body.hasAttribute('aria-busy') && document.querySelector('#scores strong')"
    )
    expect(shown.locator("#message")).to_be_empty()
    page.goto(alone(f"{site}network.html"))
    page.wait_for_function(
        "!document.body.hasAttribute('aria-busy') && document.querySelector('#scores strong')"
    )
    page.locator("#view label:has([name=show][value=split])").click()
    expect(page.locator("#scores div")).to_have_count(4, timeout=60000)
    expect(page.locator("#message")).to_be_empty()


def test_the_page_of_the_learning_agent(page, site):
    loaded = []
    page.on("request", lambda request: loaded.append(request.url))
    page.goto(alone(f"{site}maze.html"))
    options = page.locator("#example option:not([disabled])")
    for example in [None, *range(options.count())]:
        if example is not None:
            page.select_option("#example", str(example))
        page.wait_for_function(
            "!document.body.hasAttribute('aria-busy') && document.querySelector('#scores strong')"
        )
        expect(page.locator("#message")).to_be_empty()
    # It needs no more than the first page.
    assert not any("scipy" in url or "scikit" in url for url in loaded)


def test_the_page_with_several_surfaces(page, site):
    loaded = []
    page.on("request", lambda request: loaded.append(request.url))
    page.goto(alone(f"{site}compare-surfaces.html"))
    options = page.locator("#example option:not([disabled])")
    for example in [None, *range(options.count())]:
        if example is not None:
            page.select_option("#example", str(example))
        page.wait_for_function(
            "!document.body.hasAttribute('aria-busy') && document.querySelector('#results td')"
        )
        expect(page.locator("#message")).to_be_empty()
        rows = page.locator("#results tbody tr").count()
        assert rows == page.locator(".pane:not([hidden])").count() >= 2
    # It needs no more than the first page.
    assert not any("scipy" in url or "scikit" in url for url in loaded)


def test_borders_are_learned_without_a_server(page, site):
    loaded = []
    page.on("request", lambda request: loaded.append(request.url))
    plan = {"kind": "circles", "method": "street", "cost": 10, "narrow": 2, "tab": "all"}
    page.goto(alone(f"{site}borders.html#{quote(json.dumps(plan))}"))
    expect(page.locator("#all-text")).to_contain_text("Highest test accuracy", timeout=PATIENCE)
    expect(page.locator("#ends button")).to_have_count(10)
    client = create_app().test_client()
    marks = [
        client.post("/judge_border", json=plan | {"method": name}).get_json()["test"]
        for name in METHODS
    ]
    shown = page.locator("#ends small").all_inner_texts()
    assert shown == [f"{100 * mark:.1f} % test accuracy" for mark in marks]
    expect(page.locator("#message")).to_be_empty()
    assert not any("scipy" in url or "scikit" in url for url in loaded)


def test_the_labs_run_without_a_server(page, site):
    """One method of every lab, with the numbers of the ordinary backend."""
    client = create_app().test_client()
    for name, lab in LABS.items():
        page.goto(
            alone(
                f"{site}lab.html?page={name}#{quote(json.dumps({'method': list(lab.methods)[-1]}))}"
            )
        )
        page.wait_for_function(
            "!document.body.hasAttribute('aria-busy') && document.querySelector('#scores strong')",
            timeout=PATIENCE,
        )
        expect(page.locator("#message")).to_be_empty()
        page.locator("#time").press("End")
        body = {"method": list(lab.methods)[-1], "last": True}
        frame = client.post(f"/run_lab/{name}", json=body).get_json()["frames"][0]
        expect(page.locator("#now")).to_have_text(f"Step {frame['step']} of {frame['step']}")


def test_formulas_and_notebooks_without_a_server(page, site):
    page.goto(alone(site))
    ready(page)
    page.locator("#tab-worked").click()
    # Nothing beside the page answers this, so it has to wait for Python.
    worked = page.locator("#worked li").last
    expect(worked).to_contain_text("w = w − rate · g", timeout=PATIENCE)
    with page.expect_download() as saved:
        page.locator("#notebook").click()
    assert len(json.loads(saved.value.path().read_text("utf-8"))["cells"]) > 10


def test_the_page_that_finds_groups(page, site):
    loaded = []
    page.on("request", lambda request: loaded.append(request.url))
    page.goto(alone(f"{site}clusters.html"))
    options = page.locator("#example option:not([disabled])")
    for example in [None, *range(options.count())]:
        if example is not None:
            page.select_option("#example", str(example))
        page.wait_for_function(
            "!document.body.hasAttribute('aria-busy') && document.querySelector('#scores strong')"
        )
        expect(page.locator("#message")).to_be_empty()
    page.select_option("#example", label="Choosing k with the elbow")
    expect(page.locator("#counts-text")).to_contain_text("best with 4", timeout=PATIENCE)
    page.get_by_role("tab", name="Many starts").click()
    expect(page.locator("#results button").first).to_contain_text("Best", timeout=PATIENCE)
    # It needs no more than the first page.
    assert not any("scipy" in url or "scikit" in url for url in loaded)


def test_the_page_of_the_diffusion_model(page, site):
    loaded = []
    page.on("request", lambda request: loaded.append(request.url))
    # A small training: here Python calculates several times slower than on a server.
    plan = {"steps": 300, "neurons": 24, "noise_steps": 30, "walk_steps": 30, "points": 300}
    page.goto(alone(f"{site}diffusion.html#{quote(json.dumps(plan))}"))
    page.wait_for_function(
        "!document.body.hasAttribute('aria-busy') && document.querySelector('#scores strong')"
    )
    expect(page.locator("#message")).to_be_empty()
    expect(page.locator("#moment-text")).to_have_text("300 steps")
    expect(page.locator("#strip button")).to_have_count(8)
    # It has learned: the points are nearer to the real ones than those of the first network.
    distances = page.locator("#strip small")
    expect(distances.last).to_contain_text("distance")
    expect(distances.first).to_contain_text("distance")
    first, last = (float(d.inner_text().split()[1]) for d in (distances.first, distances.last))
    assert last < first / 2
    assert not any("scipy" in url or "scikit" in url for url in loaded)


def test_the_page_of_the_two_rivals(page, site):
    loaded = []
    page.on("request", lambda request: loaded.append(request.url))
    plan = {"shape": "ring", "loss": "wgan", "steps": 40, "batch": 32, "seed": 4}
    page.goto(alone(f"{site}gan.html#{quote(json.dumps(plan))}"))
    page.wait_for_function(
        "!document.body.hasAttribute('aria-busy') && document.querySelector('#scores strong')"
    )
    expect(page.locator("#message")).to_be_empty()
    expect(page.locator("#scores strong").nth(2)).to_contain_text("of 8")
    # The same game as with a server, cut into other pieces.
    client, ends = create_app().test_client(), []
    for send in (
        lambda path, body: ask(page, path, body)[1],
        lambda path, body: client.post(path, json=body).get_json(),
    ):
        job = send("begin_gan", plan)
        losses, frames = job["losses"], job["frames"]
        while job["state"] == "learning" or job["more"]:
            asked = {"id": job["id"], "since": len(losses), "frames": len(frames)}
            job = send("train_gan", asked)
            losses, frames = losses + job["losses"], frames + job["frames"]
        ends.append((losses, [frame["distance"] for frame in frames]))
    (losses, distances), right = ends
    # It learns with 4-byte numbers, so the last digits depend on the processor.
    assert len(losses) == 40
    for pair, wanted in zip(losses, right[0], strict=True):
        assert pair == pytest.approx(wanted, abs=1e-2)
    assert distances == pytest.approx(right[1], rel=1e-2)
    assert not any("scipy" in url or "scikit" in url for url in loaded)


def test_the_page_of_attention(page, site):
    loaded = []
    page.on("request", lambda request: loaded.append(request.url))
    page.goto(alone(f"{site}attention.html"))
    page.wait_for_function(
        "!document.body.hasAttribute('aria-busy') && document.querySelector('#scores strong')"
    )
    expect(page.locator("#message")).to_be_empty()
    # The same training as with a server, cut into other pieces.
    plan = {"length": 4, "symbols": 5, "steps": 40, "layers": 2, "network": True}
    client = create_app().test_client()

    def here(path, body):
        status, content = ask(page, path, body)
        assert status == 200, content
        return content

    def there(path, body):
        return client.post(path, json=body).get_json()

    ends = []
    for send in (here, there):
        job, loss = send("train_attention", plan), []
        while job["state"] == "running":
            job = send("continue_attention", {"id": job["id"], "since": len(loss)})
            loss += job["loss"]
        ends.append((job["state"], job["examples"], loss))
    (state, examples, loss), right = ends
    assert (state, examples) == right[:2]
    # It learns with 4-byte numbers, so the last digits depend on the processor.
    assert loss == pytest.approx(right[2], rel=1e-2)
    assert not any("scipy" in url or "scikit" in url for url in loaded)


def test_every_algorithm_walks_without_a_server(page, site):
    page.goto(alone(f"{site}race.html"))
    expect(page.locator("#scores strong").first).to_have_text("30 of 34", timeout=PATIENCE)
    expect(page.locator("#message")).to_be_empty()


def test_the_walk_can_be_saved_as_a_video(page, site):
    page.goto(alone(site))
    ready(page)
    button = page.locator("#film")
    if button.is_disabled():
        return expect(button).to_have_text("Video not supported")
    page.select_option("#speed", "120")
    with page.expect_download() as download:
        button.click()
    print(download.value.suggested_filename)
    # How many pictures it has depends on the speed of the machine.
    assert download.value.path().stat().st_size > 10_000


def test_networks_with_and_without_equations_work_without_a_server(page, site):
    page.goto(alone(f"{site}physics.html"))
    page.wait_for_function(
        "!document.body.hasAttribute('aria-busy') && document.querySelector('#off td')"
    )
    assert page.locator("#off tr[data-method]").count() == 7
    page.click("#tab-gain")
    page.select_option("#repeats", "3")
    page.click("#measure")
    # Every method learns from 18 sets of measurements, which is real work.
    expect(page.locator("#gain-table tbody tr")).to_have_count(6, timeout=PATIENCE)


def test_a_model_of_ones_own_is_tested_without_a_server(page, site):
    few = ["ridge", "polynomial", "neighbours", "forest", "boosting", "vectors", "network"]
    model = {"formula": "a + b * x", "loss": "(p - y)^2 / 2"}
    plan = model | {"mode": "test", "test": {"rounds": 1, "without": few}}
    page.goto(alone(f"{site}playground.html#{quote(json.dumps(plan))}"))
    expect(page.locator("#run-test")).to_be_enabled(timeout=PATIENCE)
    # The first split waits for scikit-learn.
    page.click("#run-test")
    expect(page.locator("#run-test")).to_have_text("Run it again", timeout=PATIENCE)
    assert page.locator(".entry").count() == 4
    page.locator("[name=view][value=watch]").evaluate("radio => radio.click()")
    expect(page.locator("#watch-rival .sums")).to_contain_text("on new ones", timeout=PATIENCE)


def test_the_lab_takes_a_table_without_a_server(page, site, tmp_path):
    page.goto(f"{site}playground.html")
    trained = "!document.body.hasAttribute('aria-busy') && window.desk?.board.model"
    page.wait_for_function(trained)
    file = tmp_path / "homes.csv"
    lines = [f"{40 + 7 * k % 90},{1 + k % 4},{100 + 3 * (40 + 7 * k % 90)}" for k in range(60)]
    file.write_text("size,rooms,price\n" + "\n".join(lines))
    page.set_input_files("#file", file)
    page.wait_for_function(f"{trained}.weights.length === 3")
    # A screen that needs scikit-learn waits for it.
    page.evaluate("desk.add('ready')")
    said = page.locator("[data-screen=ready] .said")
    expect(said).not_to_be_empty(timeout=PATIENCE)
    page.wait_for_function("desk.troubles.size === 0")
    expect(page.locator("#message")).to_be_empty()


def test_a_visitor_without_the_internet_is_told(visitor, site):
    page = visitor.new_page()
    page.route("**/cdn.jsdelivr.net/**", lambda route: route.abort())
    # What lies beside the page can be seen all the same. Everything else needs Python.
    page.goto(alone(site))
    ready(page)
    expect(page.locator("#message")).to_be_empty()
    page.locator("#tab-worked").click()
    expect(page.locator("#worked-note")).to_contain_text("Python could not be loaded")
    without_first_answers(page)
    page.reload()
    expect(page.locator("#message")).to_contain_text("Python could not be loaded")
    expect(page.locator("#loading")).to_have_count(0)
    page.close()
