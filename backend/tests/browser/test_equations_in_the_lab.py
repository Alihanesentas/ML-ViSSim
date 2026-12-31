"""Every simulation shows the equations of its step on the screen Math of the lab."""

import re
from pathlib import Path

import pytest
from playwright.sync_api import expect
from test_page import SEEN, address, browser  # noqa: F401
from test_told import check

PAGES = (Path(__file__).parents[3] / "frontend/js/core/pages.js").read_text("utf-8")
# The address and the name of every simulation. The Playground is the lab itself.
ALL = [
    name
    for place, name in re.findall(r'^    \["([^"]+)", "[^"]+", "([^"]+)"', PAGES, re.M)
    if not place.startswith("playground.html")
]
LAYOUT = "(name) => { desk.layout = { row: [name, 'maths'], sizes: [3, 2] }; }"
# The steps of a simulation: how many there are, and the same bar moved to a part of them.
COUNT = """(name) => {
    const inside = document.querySelector(`[data-screen=${name}] iframe`)?.contentDocument;
    return !!inside?.body && !inside.body.hasAttribute("aria-busy")
        && Number(inside.getElementById("time")?.max) > 1;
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

    def beside(name):
        problems.clear()
        page.evaluate(LAYOUT, name)
        page.wait_for_function(COUNT, arg=name, timeout=60_000)
        page.locator(f"[data-screen={name}] header h2").click()
        return page

    yield beside
    page.close()
    assert not problems


def test_all_simulations_are_found():
    assert len(ALL) == len(set(ALL)) == 56


@pytest.mark.parametrize("name", ALL)
def test_a_simulation_shows_its_equations(lab, name):
    page = lab(name)
    for part in (0.3, 0.8):
        page.evaluate(MOVE, [name, part])
        page.wait_for_function(f"(name) => ({TOLD})(name)?.equations.length", arg=name)
        expect(page.locator("[data-screen=maths] .term").first).to_be_visible(timeout=20_000)
        told = page.evaluate(f"(name) => JSON.parse(JSON.stringify(({TOLD})(name)))", name)
        # Every line of a formula has the numbers behind it.
        rows = [row for one in told["equations"] for row in one["rows"]]
        assert any(row["numbers"] for row in rows)
        assert not [row["text"] for row in rows if re.search("undefined|NaN", row["numbers"])]


def test_the_numbers_of_the_maze_give_what_it_shows(lab):
    """Its equations are put together on the page, from the numbers of the training."""
    page = lab("maze")
    for part in (0.05, 0.2, 0.4, 0.6, 0.8, 0.95):
        page.evaluate(MOVE, ["maze", part])
        page.wait_for_function(f"(name) => ({TOLD})(name)", arg="maze")
        assert check(
            page.evaluate(f"(name) => JSON.parse(JSON.stringify(({TOLD})(name)))", "maze")[
                "equations"
            ]
        )
