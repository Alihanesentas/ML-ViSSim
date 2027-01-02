"""The lab has one context: data, model, cost, hyperparameters. Each screen follows what it uses."""

import json

import pytest
from test_desk import READY
from test_page import SEEN, address, browser  # noqa: F401

DATA, MODEL = ["table", "data", "groups", "odd", "ready"], ["features", "training", "loss", "maths"]
MODEL += ["predictions", "checks"]
PAGES = ["curves", "clusters", "unusual", "diffusion"]
QUIET = """() => !document.body.hasAttribute("aria-busy")
    && [...document.querySelectorAll("iframe")].every((one) => one.contentDocument?.body
        && !one.contentDocument.body.hasAttribute("aria-busy")
        && one.contentDocument.getElementById("time")?.max > 1)"""

CHANGES = {
    "data": """page.acts.dropLoss({ data: { ...page.state.plan.data,
        formula: "1.4 cos(x) + 0.3 x" } })""",
    "model": "page.acts.dropLoss({ formula: 'a * sin(b * x) + c' })",
    "cost": "page.acts.dropLoss({ loss: 'abs(p - y)' })",
    "rate": """page.acts.dropLoss({ walkers: [{ algorithm: "Adam",
        settings: { learning_rate: 0.3 } }] })""",
}


@pytest.fixture(scope="module")
def lab(browser, address):  # noqa: F811
    page, problems = browser.new_page(viewport={"width": 1440, "height": 900}), []
    page.add_init_script(SEEN)
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.goto(f"{address}playground.html?example=1")
    page.wait_for_function(READY, timeout=60_000)
    yield page
    page.close()
    assert not problems


def settle(page):
    page.wait_for_timeout(700)
    page.wait_for_function(QUIET, timeout=90_000)
    page.wait_for_timeout(1000)
    page.wait_for_function(QUIET, timeout=90_000)


def change(page, what):
    """Changes one part of the context by hand and gives the questions it led to."""
    asked = []
    hear = lambda one: one.method == "POST" and asked.append(one)  # noqa: E731
    page.on("request", hear)
    page.evaluate(CHANGES[what])
    settle(page)
    page.remove_listener("request", hear)
    return asked


def picture(page, name):
    return page.locator(f"[data-screen={name}] .body").first.screenshot(animations="disabled")


def shown(page, names):
    page.evaluate("(names) => { desk.layout = { row: names }; }", names)
    settle(page)
    return {name: picture(page, name) for name in names}


@pytest.mark.parametrize("what", ["data", "model", "cost", "rate"])
@pytest.mark.parametrize("names", [DATA, MODEL[:3], MODEL[3:]], ids=["data", "model", "rest"])
def test_a_screen_changes_with_what_it_uses(lab, what, names):
    lab.select_option("#example", "0")
    settle(lab)
    lab.select_option("#example", "1")
    settle(lab)
    before = shown(lab, names)
    change(lab, what)
    after = {name: picture(lab, name) for name in names}
    follows = [name for name in names if what == "data" or name in MODEL]
    assert set(follows) <= {name for name in names if before[name] != after[name]}


@pytest.mark.parametrize("name", PAGES)
def test_a_simulation_gets_the_rows_of_the_desk_and_no_others(lab, name):
    lab.select_option("#example", "0")
    settle(lab)
    lab.select_option("#example", "1")
    settle(lab)
    heard = []
    hear = lambda one: one.method == "POST" and heard.append(one)  # noqa: E731
    lab.on("request", hear)
    shown(lab, ["features", name])
    lab.remove_listener("request", hear)
    first = [json.loads(one.post_data).get("given") for one in heard]
    rows = [one for one in first if one]
    assert rows and rows[0]["rows"][0][0] == lab.evaluate("desk.board.table.columns.x[0]")
    before = picture(lab, name)
    # Another model asks the backend for nothing: what a page shows of it, it calculates itself.
    asked = [one for one in change(lab, "model") if '"given"' in (one.post_data or "")]
    assert not asked
    asked = [
        json.loads(one.post_data)["given"]
        for one in change(lab, "data")
        if '"given"' in one.post_data
    ]
    assert (
        asked
        and asked[-1]["y" if name == "curves" else "rows"]
        != rows[0]["y" if name == "curves" else "rows"]
    )
    assert picture(lab, name) != before
