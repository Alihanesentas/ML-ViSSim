"""What the introduction says, done in the lab: its numbers come out there too."""

import json
import re
from pathlib import Path

import pytest
from playwright.sync_api import expect
from test_desk import lab, ready  # noqa: F401
from test_page import address, browser  # noqa: F401

SHOWN = json.loads(
    (Path(__file__).parents[3] / "frontend" / "assets" / "intro" / "sine.json").read_text("utf-8")
)
IDLE = "!document.body.hasAttribute('aria-busy')"


def settle(page):
    page.wait_for_timeout(700)
    page.wait_for_function(IDLE, timeout=60_000)
    page.wait_for_timeout(300)


def costs(page, step):
    return page.evaluate(f"page.state.result.runs.map((run) => run.cost.at({step}))")


@pytest.fixture
def sine(lab, tmp_path):  # noqa: F811
    """The lab with the table of the introduction and the same model, cost and algorithms."""
    page = lab()
    ready(page)
    rows = zip(SHOWN["x"], SHOWN["y"]["clean"], strict=True)
    file = tmp_path / "sine.csv"
    file.write_text("x,y\n" + "\n".join(f"{x},{y}" for x, y in rows))
    page.set_input_files("#file", file)
    expect(page.locator("#file-note")).to_contain_text("120")
    settle(page)
    # The example brings its model and its cost to the table that is open.
    page.select_option("#example", label="Sine model, Adam and particle swarm")
    settle(page)
    expect(page.locator("#file-note")).to_contain_text("120")
    return page


def test_the_button_opens_the_example(lab):  # noqa: F811
    page = lab("intro.html")
    page.wait_for_selector("body[data-ready]")
    page.locator("#pages .actions .first").first.click()
    expect(page).to_have_url(re.compile(r"/playground\.html"))
    ready(page)
    assert page.evaluate("page.state.plan.formula") == "a * sin(b * x)"
    names = page.evaluate("page.state.plan.walkers.map((one) => one.algorithm)")
    assert names == ["Adam", "ParticleSwarm"]
    adam, swarm = costs(page, -1)
    assert adam > 1 and swarm < 0.05


def test_an_equation_is_one_more_term_of_the_same_cost(sine):
    """In the units of the table: a lab that standardizes x would take other derivatives."""
    page, (plain, with_law) = sine, SHOWN["terms"]
    expect(page.locator("#scaled")).to_be_checked()
    page.click("#fold")
    page.fill("#new-equation", "p'' + 2.89 p = 0")
    page.click("#add-equation")
    settle(page)
    page.get_by_label("Weight of equation 1").fill("0.2")
    page.keyboard.press("Tab")
    settle(page)
    expect(page.locator("#about-scaled")).not_to_have_attribute("hidden", "")
    expect(page.locator("#scaled")).not_to_be_checked()
    expect(page.locator("#scaled")).to_be_disabled()
    assert costs(page, 0) == pytest.approx([with_law["start"]["cost"]] * 2)
    # Every screen has the columns as they are in the table, too.
    ends = [min(SHOWN["x"]), max(SHOWN["x"])]
    assert abs(page.evaluate("desk.board.table.spans.x[0]") - ends[0]) < 0.1
    assert abs(page.evaluate("desk.board.table.spans.x[1]") - ends[1]) < 0.1
    assert page.evaluate("page.state.plan.formula") == "a * sin(b * x)"
    page.click("#fold")
    line = page.locator("#small-formula .of-cost")
    assert line.locator(".sign").all_inner_texts() == ["cost =", "+"]
    page.click("#fold")
    # Without its weight the cost is that of the data alone.
    page.get_by_label("Weight of equation 1").fill("0")
    page.keyboard.press("Tab")
    settle(page)
    assert costs(page, 0) == pytest.approx([plain["start"]["cost"]] * 2)
    page.get_by_label("Remove equation 1").click()
    settle(page)
    expect(page.locator("#scaled")).to_be_checked()


def test_both_algorithms_end_where_the_introduction_says(sine):
    page = sine
    page.evaluate("document.querySelector('#scaled').click()")
    settle(page)
    shares = page.evaluate("[page.state.plan.data.validation, page.state.plan.data.share]")
    assert shares == [0.2, 0.2]
    said = [run["cost"][-1] for run in SHOWN["surface"]["runs"]]
    assert costs(page, 120) == pytest.approx(said, abs=1e-4)


def test_the_test_rows_are_asked_once_and_last(sine):
    page = sine
    page.evaluate("document.querySelector('#scaled').click()")
    page.evaluate("desk.layout = { row: ['features', 'compare'] }")
    settle(page)
    screen = page.locator("[data-screen=compare]")
    screen.get_by_role("button", name="Run 5-fold cross-validation").click()
    last = screen.get_by_role("button", name=re.compile("Evaluate your model and .* test rows"))
    expect(last).to_be_visible(timeout=90_000)
    last.click()
    expect(screen).to_contain_text("24 test rows", timeout=60_000)
