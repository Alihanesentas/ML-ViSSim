"""The bar of the player shows the run as a spectrum: red is the highest value, violet the least."""

import re

import pytest
from playwright.sync_api import expect
from test_page import SEEN, address, alone, browser  # noqa: F401

PAGES = {
    "index.html": 2,
    "race.html": 1,
    "maze.html": 1,
    "network.html": 2,
    "diffusion.html": 1,
    "clusters.html": 1,
    "borders.html": 2,
    "compare-surfaces.html": 2,
    "physics.html": 2,
    "lab.html?page=curves": 1,
    "playground.html": 1,
}
STRIPS = """() => {
  const strips = document.querySelector('#time').style.getPropertyValue('--course');
  return strips.split('linear-gradient').slice(1).map((strip) => [
    ...strip.matchAll(/rgb\\((\\d+) (\\d+) (\\d+)\\)/g),
  ].map((found) => found.slice(1).map(Number)));
}"""


@pytest.fixture
def page(browser):  # noqa: F811
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    page.add_init_script(SEEN)
    problems = []
    page.on("pageerror", lambda error: problems.append(str(error)))
    yield page
    page.close()
    assert not problems


def strips(page, url):
    page.goto(alone(url))
    expect(page.locator("#time")).to_have_class(re.compile("course"), timeout=60_000)
    return page.evaluate(STRIPS)


@pytest.mark.parametrize("name", PAGES)
def test_the_bar_has_the_colours_of_the_run(page, address, name):  # noqa: F811
    found = strips(page, address + name)
    assert len(found) == PAGES[name]
    assert len({tuple(colour) for strip in found for colour in strip}) > 3
    assert page.locator("#time").get_attribute("title").startswith("Colour of the bar: ")


def test_a_training_goes_from_red_to_violet(page, address):  # noqa: F811
    training = strips(page, f"{address}network.html")[0]
    (red, _, blue), (late_red, _, late_blue) = training[0], training[-1]
    assert red > blue and late_blue > late_red


def test_the_colours_follow_the_look(page, address):  # noqa: F811
    dark = strips(page, f"{address}clusters.html")
    page.locator("#theme").click()
    assert page.evaluate(STRIPS) != dark


def test_the_bar_of_the_lab_is_the_cost_of_its_runs(page, address):  # noqa: F811
    page.goto(f"{address}playground.html?example=1")
    bar = page.locator("#timeline #time")
    expect(bar).to_have_class(re.compile("course"), timeout=60_000)
    found = page.evaluate(STRIPS)
    assert len(found) == 2, "Adam and the particle swarm"
    assert "Adam, Particle swarm" in bar.get_attribute("title")
    # Each colour is that of the cost at its place, and the swarm ends lower.
    assert found[0][-1] != found[1][-1]
    assert found[1][-1][2] > found[1][-1][0]
    # A run that is changed in its middle cuts the bar, and the one without the change is below.
    page.evaluate("page.go(80)")
    page.locator("#step-in").click()
    assert bar.evaluate("(bar) => bar.style.getPropertyValue('--cut')") == "40%"
    page.locator("#weights input[type=range]").first.press("ArrowRight")
    page.wait_for_function(f"({STRIPS})().length === 4", timeout=60_000)
