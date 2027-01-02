"""Picture, charts, equations and numbers show the same step, and what is pointed at in one of them
lights up in the others."""

import json
import re
from urllib.parse import quote

import pytest
from playwright.sync_api import expect
from test_page import SEEN, address, alone, browser  # noqa: F401

# Every page with a chart over its steps: its address, the tab that holds the chart, and the chart.
CHARTS = {
    "curves": ("lab.html?page=curves", None, "#chart-0"),
    "swarms": ("lab.html?page=swarms", None, "#chart-0"),
    "surface": ("index.html", None, "#cost"),
    "network": ("network.html", None, "#loss"),
    "clusters": ("clusters.html", None, "#progress"),
    "borders": ("borders.html", None, "#progress"),
    "maze": ("maze.html", None, "#reward"),
    "gan": ("gan.html", None, "#loss"),
    "diffusion": ("diffusion.html", "tab-distance", "#distance"),
    "attention": ("attention.html", None, "#right"),
    "physics": ("physics.html", "tab-curves", "#sizes"),
    "race": ("race.html", None, "#cost"),
    "side": ("compare-surfaces.html", None, "#cost"),
}


@pytest.fixture
def page(browser):  # noqa: F811
    page, problems = browser.new_page(viewport={"width": 1440, "height": 900}), []
    page.add_init_script(SEEN)
    page.on("pageerror", lambda error: problems.append(str(error)))
    yield page
    page.close()
    assert not problems


def open_page(page, address, place):  # noqa: F811
    page.goto(alone(f"{address}{place}"))
    page.wait_for_function(
        "!document.body.hasAttribute('aria-busy') && document.getElementById('time')?.max > 1",
        timeout=60_000,
    )


def still(page):
    """Nothing plays any more, and the bar stands at its last step."""
    play = page.locator("#play")
    if play.get_attribute("aria-label") == "Pause":
        play.click()
    page.evaluate(
        "() => { const bar = document.getElementById('time'); bar.step = 1; bar.value = bar.max;"
        "bar.dispatchEvent(new Event('input', { bubbles: true })); }"
    )


def at(page):
    return float(page.locator("#time").input_value())


def spot(page, chart, part):
    """A place in the frame of a chart, so far from its left end."""
    box = page.locator(f"{chart} .frame rect").bounding_box()
    return box["x"] + part * box["width"], box["y"] + 0.6 * box["height"]


def open_chart(page, address, name):  # noqa: F811
    """Opens a page at the last step of its run, with the tab that holds its chart."""
    place, tab, chart = CHARTS[name]
    open_page(page, address, place)
    if tab:
        page.locator(f"#{tab}").click()
    expect(page.locator(f"{chart}.timed")).to_be_visible(timeout=20_000)
    still(page)
    return chart


@pytest.mark.parametrize("name", CHARTS)
def test_a_chart_leads_the_page_to_a_step(page, address, name):  # noqa: F811
    chart = open_chart(page, address, name)
    last, words = at(page), page.locator("#now").inner_text()
    page.mouse.move(*spot(page, chart, 0.3))
    page.wait_for_function("(last) => document.getElementById('time').value < last", arg=last)
    shown = at(page)
    assert 0 < shown < last and page.locator("#now").inner_text() != words
    # All charts that are open have their cursor there, and say what their lines are.
    expect(page.locator(f"{chart} .tip")).to_be_visible()
    cursors = page.evaluate(
        "() => [...document.querySelectorAll('svg.timed')].filter((one) => one.checkVisibility()"
        " && one.childElementCount).map((one) => one.getAttribute('aria-valuenow'))"
    )
    if name == "diffusion":
        # One of its charts goes over the sampling steps, the other one over the noise that is left.
        noise = re.match(r"t = (\d+)", page.locator("#now").inner_text())[1]
        assert set(cursors) == {f"{shown:g}", noise}
    else:
        assert cursors and len(set(cursors)) == 1
    # Without the pointer everything is as before.
    page.mouse.move(2, 2)
    page.wait_for_function("(last) => document.getElementById('time').value == last", arg=last)
    assert page.locator("#now").inner_text() == words
    expect(page.locator(".plot .tip")).to_have_count(0)
    # A click stays, and so does the end of a drag.
    page.mouse.click(*spot(page, chart, 0.3))
    page.mouse.move(2, 2)
    assert at(page) == shown
    page.mouse.move(*spot(page, chart, 0.3))
    page.mouse.down()
    page.mouse.move(*spot(page, chart, 0.6), steps=4)
    page.mouse.up()
    page.mouse.move(2, 2)
    dragged = at(page)
    assert shown < dragged < last


@pytest.mark.parametrize("name", ["curves", "network", "diffusion", "maze"])
def test_the_keys_move_along_a_chart(page, address, name):  # noqa: F811
    chart = open_chart(page, address, name)
    last, control = at(page), page.locator(chart)
    expect(control).to_have_attribute("role", "slider")
    control.focus()
    page.keyboard.press("ArrowLeft")
    assert at(page) == last - 1
    expect(page.locator(f"{chart} .tip")).to_be_visible()
    page.keyboard.press("Home")
    assert at(page) == 0
    page.keyboard.press("ArrowRight")
    assert at(page) == 1
    said = control.get_attribute("aria-valuetext")
    page.keyboard.press("End")
    assert at(page) == last and control.get_attribute("aria-valuetext") != said
    page.keyboard.press("Tab")
    assert at(page) == last


ROWS = """() => told().equations.flatMap(({ rows, total }) => [...rows, ...(total ? [total] : [])])
    .map(({ text, mark }) => ({ text, ...mark }))"""


def with_equations(page, address, place):  # noqa: F811
    open_page(page, address, place)
    still(page)
    page.locator("#math-key").click()
    expect(page.locator("#math-beside .term").first).to_be_visible(timeout=20_000)
    return page.evaluate(ROWS)


def term(page, text):
    """The line of the equations with this formula, found by what it is called in the page."""
    k = next(k for k, row in enumerate(page.evaluate(ROWS)) if row["text"] == text)
    return page.locator("#math-beside .term").nth(k)


def test_a_line_of_the_equations_shows_its_chart_and_its_place(page, address):  # noqa: F811
    settings = quote(json.dumps({"method": "gaussian"}))
    rows = with_equations(page, address, f"lab.html?page=unusual#{settings}")
    line = next(row for row in rows if row.get("line"))
    term(page, line["text"]).hover()
    expect(page.locator("#chart-0.sorted path.lit").first).to_be_attached()
    assert page.locator("#chart-0 path.lit").first.get_attribute("data-line") == line["line"]
    about = next(row for row in rows if row.get("at"))
    term(page, about["text"]).hover()
    expect(page.locator(".rings i")).to_have_count(len(about["at"]))
    page.mouse.move(2, 2)
    expect(page.locator(".rings i")).to_have_count(0)
    expect(page.locator(".plot.sorted")).to_have_count(0)


def test_a_dot_of_the_picture_shows_its_line_in_the_equations(page, address):  # noqa: F811
    rows = with_equations(page, address, "clusters.html")
    term(page, next(row["text"] for row in rows if row.get("at"))).hover()
    ring = page.locator(".rings i").first.bounding_box()
    page.mouse.move(2, 2)
    expect(page.locator("#math-beside .term.lit")).to_have_count(0)
    page.mouse.move(ring["x"] + ring["width"] / 2, ring["y"] + ring["height"] / 2)
    expect(page.locator("#math-beside .term.lit").first).to_be_visible()
    # Where the results stand beside the picture, their column has room for the equations.
    assert page.locator("#math-beside").bounding_box()["width"] > 350


def test_a_neuron_and_its_term_belong_together(page, address):  # noqa: F811
    with_equations(page, address, "network.html")
    term(page, "w_2*h_2").hover()
    ring = page.locator(".rings i")
    expect(ring).to_have_count(1)
    box = ring.bounding_box()
    page.mouse.move(2, 2)
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    expect(page.locator(".of-dot b").first).to_have_text("Layer 2, neuron 2")
    expect(term(page, "w_2*h_2")).to_have_class(re.compile(r"\blit\b"))


def test_open_equations_stand_beside_the_picture_on_every_page(page, address):  # noqa: F811
    with_equations(page, address, "lab.html?page=curves")
    picture, math = (page.locator(one).bounding_box() for one in ("#stage", "#math-beside"))
    assert math["x"] >= picture["x"] + picture["width"] and math["height"] > picture["height"]
    # The next page remembers it, and a narrow window folds them up below the results again.
    open_page(page, address, "lab.html?page=swarms")
    expect(page.locator("main.with-math #math-beside .term").first).to_be_visible(timeout=20_000)
    page.set_viewport_size({"width": 900, "height": 900})
    expect(page.locator("#facts > #math-beside")).to_be_attached()
    page.set_viewport_size({"width": 1440, "height": 900})
    page.locator("#math-key").click()
    expect(page.locator("main.with-math")).to_have_count(0)
