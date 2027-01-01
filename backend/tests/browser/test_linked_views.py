"""Picture, charts, equations and numbers show the same step, and what is pointed at in one of them lights up in the others."""

import pytest
from playwright.sync_api import expect
from test_page import SEEN, address, browser  # noqa: F401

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
    "diffusion": ("diffusion.html", None, "#distance"),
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
    page.goto(f"{address}{place}{'&' if '?' in place else '?'}alone")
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


@pytest.mark.parametrize("name", CHARTS)
def test_a_chart_leads_the_page_to_a_step(page, address, name):  # noqa: F811
    place, tab, chart = CHARTS[name]
    open_page(page, address, place)
    if tab:
        page.locator(f"#{tab}").click()
    expect(page.locator(f"{chart}.timed")).to_be_visible(timeout=20_000)
    still(page)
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
    place, _, chart = CHARTS[name]
    open_page(page, address, place)
    expect(page.locator(f"{chart}.timed")).to_be_visible(timeout=20_000)
    still(page)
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
