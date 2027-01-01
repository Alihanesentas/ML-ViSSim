"""Every simulation shows the equations of its step: on the screen Math of the lab, or by itself."""

import re
from pathlib import Path

import pytest
from playwright.sync_api import expect
from test_page import SEEN, address, browser  # noqa: F401
from test_told import check

PAGES = (Path(__file__).parents[3] / "frontend/js/core/pages.js").read_text("utf-8")
# The address and the name of every simulation. The Playground is the lab itself.
ALL = {
    name: place
    for place, name in re.findall(r'^    \["([^"]+)", "[^"]+", "([^"]+)"', PAGES, re.M)
    if not place.startswith("playground.html")
}
# Those that take the data of the desk, and an example that fits them.
USES = (Path(__file__).parents[3] / "frontend/js/screens/uses.js").read_text("utf-8")
ON_DATA = re.findall(r"(\w+): \"", re.search(r"const PAGES = \{(.+)\}", USES)[1])
# The surfaces have a panel of their own for the numbers of a step: test_worked_panel.py
ALONE = [name for name in ALL if name not in {*ON_DATA, "index", "race", "side"}]
LAYOUT = "(name) => { desk.layout = { row: [name, 'maths'], sizes: [3, 2] }; }"
# The steps of a simulation: how many there are, and the same bar moved to a part of them.
# A law with few terms has one.
COUNT = """(name) => {
    const frame = document.querySelector(`[data-screen=${name}] iframe`);
    const inside = frame?.contentDocument;
    return !!inside?.body && !inside.body.hasAttribute("aria-busy")
        && (Number(inside.getElementById("time")?.max) > 1
            || (name === "law" && !!frame.contentWindow.told?.()?.equations.length));
}"""
MOVE = """([name, part]) => {
    const bar = document.querySelector(`[data-screen=${name}] .own-bar input`);
    bar.value = Math.max(1, Math.round(part * bar.max));
    bar.dispatchEvent(new Event("input", { bubbles: true }));
}"""
TOLD = "(name) => document.querySelector(`[data-screen=${name}] iframe`).contentWindow.told()"


@pytest.fixture(scope="module")
def lab(browser, address):  # noqa: F811
    page, problems = browser.new_page(viewport={"width": 1360, "height": 760}), []
    page.add_init_script(SEEN)
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.goto(f"{address}playground.html")
    page.wait_for_function("window.desk?.board.table", timeout=60_000)

    fits = {
        "borders": "Logistic regression",
        "network": "Logistic regression",
        "asking": "Logistic regression",
        "flow": "Logistic regression",
        "dimensions": "Friedman function, ten features",
    }

    def beside(name):
        problems.clear()
        example = fits.get(name, "Sine model, Adam and particle swarm")
        if page.locator("#example option:checked").inner_text() != example:
            page.select_option("#example", label=example)
            page.wait_for_timeout(300)
            page.wait_for_function("!document.body.hasAttribute('aria-busy')", timeout=60_000)
        page.evaluate(LAYOUT, name)
        page.wait_for_function(COUNT, arg=name, timeout=60_000)
        page.locator(f"[data-screen={name}] header h2").click()
        return page

    yield beside
    page.close()
    assert not problems


def test_all_simulations_are_found():
    assert len(ALL) == 56 and len(ON_DATA) == 16 and set(ON_DATA) < set(ALL)


def equations_of(told):
    # Every line of a formula has the numbers behind it.
    rows = [row for one in told["equations"] for row in one["rows"]]
    assert any(row["numbers"] for row in rows)
    assert not [row["text"] for row in rows if re.search("undefined|NaN", row["numbers"])]


@pytest.mark.parametrize("name", ON_DATA)
def test_a_simulation_shows_its_equations(lab, name):
    page = lab(name)
    for part in (0.3, 0.8):
        page.evaluate(MOVE, [name, part])
        page.wait_for_function(f"(name) => ({TOLD})(name)?.equations.length", arg=name)
        expect(page.locator("[data-screen=maths] .term").first).to_be_visible(timeout=20_000)
        equations_of(page.evaluate(f"(name) => JSON.parse(JSON.stringify(({TOLD})(name)))", name))


@pytest.fixture(scope="module")
def own(browser, address):  # noqa: F811
    page, problems = browser.new_page(viewport={"width": 1360, "height": 760}), []
    page.add_init_script(SEEN)
    # A page remembers that its equations were open. Here every page starts as on a first visit.
    page.add_init_script("localStorage.removeItem('equations beside')")
    page.on("pageerror", lambda error: problems.append(str(error)))

    def by_itself(name):
        place = ALL[name]
        page.goto(f"{address}{place}{'&' if '?' in place else '?'}alone")
        page.wait_for_function(
            "!document.body.hasAttribute('aria-busy') && document.getElementById('time').max > 1",
            timeout=60_000,
        )
        return page

    yield by_itself
    page.close()
    assert not problems


TO = """(part) => {
    const bar = document.getElementById("time");
    bar.value = Math.max(1, Math.round(part * bar.max));
    bar.dispatchEvent(new Event("input", { bubbles: true }));
}"""


@pytest.mark.parametrize("name", ALONE)
def test_a_page_by_itself_folds_up_its_equations(own, name):
    page = own(name)
    for part in (0.3, 0.8):
        page.evaluate(TO, part)
        page.wait_for_function("told()?.equations.length")
        equations_of(page.evaluate("JSON.parse(JSON.stringify(told()))"))
    page.locator("#math-beside > summary").click()
    expect(page.locator("#math-beside .term").first).to_be_visible(timeout=20_000)


def test_the_numbers_of_the_maze_give_what_it_shows(own):
    """Its equations are put together on the page, from the numbers of the training."""
    page = own("maze")
    for part in (0.05, 0.2, 0.4, 0.6, 0.8, 0.95):
        page.evaluate(TO, part)
        page.wait_for_function("told()")
        assert check(page.evaluate("JSON.parse(JSON.stringify(told()))")["equations"])
