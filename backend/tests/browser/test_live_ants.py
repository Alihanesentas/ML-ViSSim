"""The slide "Ant colony" calculates in the page. Here the backend does the same."""

import json
import math
import re
from types import SimpleNamespace

import numpy as np
import pytest
from playwright.sync_api import expect
from test_intro_page import go, open_at, rests  # noqa: F401
from test_page import address, browser  # noqa: F401

from labs.ants import Colony, distances
from tests.unit import record_slides

SLIDE, PART = ".slide[data-show=ants]", 8
KEPT = json.loads((record_slides.FOLDER / "ants.json").read_text("utf-8"))
PLACES, METRES = np.array(KEPT["cities"]), 480

WALK = """async ([places, ants, elite, fade, beta, rounds]) => {
    const live = await import("/js/intro/live/ants.js"), n = places.length;
    const chance = new live.Chance([7, 3, n]), table = live.distances(places), found = [];
    let one = live.begun(places, ants);
    for (let k = 0; k < rounds; k++) {
        one = live.iterate(one, table, live.chancesOf(chance, n, ants), { beta, fade, elite });
        found.push({ scent: [...one.scent], best: [...one.best], tall: one.tall, mean: one.mean });
    }
    return found;
}"""
CHANCES = """async (seeds) => {
    const { Chance } = await import("/js/intro/live/ants.js"), chance = new Chance(seeds);
    const numbers = (many) => Array.from({ length: many }, () => chance.random());
    return [numbers(50), chance.shuffled([...Array(52).keys()]), chance.shuffled([0, 1, 2, 3]),
        numbers(50)];
}"""


@pytest.fixture(scope="module")
def paper(browser, address):  # noqa: F811
    """A page that only calculates, without the introduction around it."""
    page = browser.new_page()
    page.goto(f"{address}assets/intro/sine.json")
    yield page
    page.close()


@pytest.mark.parametrize("seeds", [[7, 3, 52], [0, 0, 0], [7, 4294967295, 12]])
def test_its_random_numbers_are_those_of_numpy(paper, seeds):
    first, many, few, last = paper.evaluate(CHANCES, seeds)
    rng = np.random.default_rng(seeds)
    assert first == rng.random(50).tolist()
    assert (many, few) == (rng.permutation(52).tolist(), rng.permutation(4).tolist())
    assert last == rng.random(50).tolist()


@pytest.mark.parametrize(
    ("places", "fade", "beta", "elite"),
    [(PLACES, 0.5, 5, 8), (PLACES, 0.05, 1.5, 0), (PLACES[:9], 0.95, 0, 8)],
)
def test_every_iteration_is_the_one_of_the_backend(paper, places, fade, beta, elite):
    given = SimpleNamespace(ants=20, near=beta, fade=fade, elite=elite)
    rng = np.random.default_rng([7, 3, len(places)])
    colony = Colony(distances(places), rng, given, "system")
    for one in paper.evaluate(WALK, [places.tolist(), 20, elite, fade, beta, 40]):
        talls = colony.learn(colony.walk())
        assert one["best"] == colony.best.tolist()
        assert one["tall"] == pytest.approx(colony.tall, rel=1e-12)
        assert one["mean"] == pytest.approx(talls.mean(), rel=1e-12)
        np.testing.assert_allclose(np.reshape(one["scent"], colony.scent.shape), colony.scent)


# ---- What a hand does


def length(page) -> int:
    return int(re.search(r"length (\d+)", page.locator("#told").inner_text())[1])


def ready(open_at, size="desk"):  # noqa: F811
    page = open_at(size)
    go(page, PART)
    # As in the lab: after 150 iterations the colony is a little above the shortest tour.
    last = KEPT["frames"][-1]
    share = re.search(r"([\d.]+) %", last["longer"])[1]
    expect(page.locator("#told")).to_have_text(
        re.compile(rf"^Iteration 150, length \d+, {re.escape(share)} % above the shortest$"),
        timeout=60_000,
    )
    return page


def spot(page, k):
    """Where a place of the map lies in the window."""
    box, phone = page.locator(f"{SLIDE} .picture").bounding_box(), page.viewport_size["width"] < 500
    top = float(
        page.locator(f"{SLIDE} .picture").evaluate(
            "(one) => parseFloat(getComputedStyle(one).getPropertyValue('--over'))"
        )
    )
    low, high = PLACES.min(axis=0), PLACES.max(axis=0)
    scale = min((box["width"] - 44) / (high - low)[0], (box["height"] - top - 44) / (high - low)[1])
    x, y = (PLACES[k] - (low + high) / 2) * scale
    assert scale > (20 if phone else 50)
    return box["x"] + box["width"] / 2 + x, box["y"] + (top + box["height"]) / 2 - y


def test_a_place_that_is_dragged_changes_the_tour(open_at):  # noqa: F811
    page = ready(open_at)
    before, x, y = length(page), *spot(page, 6)
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x - 120, y + 90, steps=8)
    page.mouse.up()
    # It goes on with the pheromone it has, for sixty iterations more.
    expect(page.locator("#told")).to_have_text(re.compile(r"^Iteration 210, length \d+$"))
    assert length(page) != before
    expect(page.locator(f"{SLIDE} .trace path[opacity]")).not_to_have_count(0)
    page.locator(f"{SLIDE} .past button", has_text="Undo").click()
    expect(page.locator("#told")).to_have_text(re.compile(rf"^Iteration 150, length {before}, "))


def number(text) -> float:
    return float(text.replace("−", "-").replace(" ", ""))


def test_the_calculation_gives_what_it_says(open_at):  # noqa: F811
    page = ready(open_at)
    page.mouse.click(*spot(page, 20))
    lines = page.locator(f"{SLIDE} .sum .line")
    expect(lines).to_have_count(4)
    for k in (0, 1):
        place, scent, far, beta, whole = re.match(
            r"to place (\d+): (.+) · \(1/(.+)\)\^(.+) / (.+)$",
            lines.nth(k).locator("small").inner_text(),
        ).groups()
        value = number(lines.nth(k).locator("b").inner_text())
        assert np.linalg.norm(PLACES[20] - PLACES[int(place) - 1]) == pytest.approx(
            number(far), rel=6e-3
        )
        worked = number(scent) * (1 / number(far)) ** number(beta) / number(whole)
        assert value == pytest.approx(worked, rel=0.06)
    share, old, new = re.match(
        r"(.+) · (.+) \+ (.+), left there", lines.nth(2).locator("small").inner_text()
    ).groups()
    value = number(lines.nth(2).locator("b").inner_text())
    assert value == pytest.approx(number(share) * number(old) + number(new), rel=0.02)
    told = number(lines.nth(3).locator("b").inner_text())
    assert told == pytest.approx(length(page), abs=1)


def test_without_the_distance_the_tour_is_long(open_at):  # noqa: F811
    page = ready(open_at)
    good, field = length(page), page.locator(f"{SLIDE} .setting[data-name=beta] [type=number]")
    field.fill("0")
    field.press("Enter")
    page.wait_for_function(
        "(good) => { const n = /Iteration 150, length (\\d+)/.exec(told.textContent); "
        "return n && Number(n[1]) > 1.3 * good; }",
        arg=good,
        timeout=60_000,
    )
    sliders = page.locator(f"{SLIDE} .setting [type=range]")
    expect(sliders).to_have_count(2)
    for one in range(2):
        expect(sliders.nth(one)).to_have_attribute("data-known", "", timeout=60_000)


def test_a_finger_chooses_a_place_and_the_slide_stays(open_at):  # noqa: F811
    page = ready(open_at, "phone")
    first = page.locator(f"{SLIDE} .sum .line small").first
    before = first.inner_text()
    page.touchscreen.tap(*spot(page, 20))
    expect(first).not_to_have_text(before)
    rests(page, PART)
    assert math.isfinite(length(page))
