"""The page on which every algorithm walks down the same surface."""

import json
import re
from urllib.parse import quote, unquote

import pytest
from playwright.sync_api import expect
from test_film import saved
from test_page import SEEN, address, alone, browser, ready, stop  # noqa: F401


@pytest.fixture
def page(browser, address):  # noqa: F811
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    page.add_init_script(SEEN)
    problems = []
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.goto(alone(f"{address}race.html"))
    settled(page)
    yield page
    page.close()
    assert not problems


def settled(page):
    page.wait_for_function(
        "!document.body.hasAttribute('aria-busy') && document.querySelector('#scores strong')"
    )


def at_the_end(page):
    stop(page)
    page.evaluate(
        """() => {
            const time = document.getElementById("time");
            time.value = time.max;
            time.dispatchEvent(new Event("input"));
        }"""
    )


def arrived(page):
    """The algorithms in the order of their arrival, with their steps."""
    page.click("#tab-ranking")
    rows = page.locator("#ranking tbody tr").evaluate_all(
        "(rows) => rows.map((row) => [...row.children].map((cell) => cell.innerText.trim()))"
    )
    return {name: int(steps) for name, steps, *_ in rows if steps != "–"}


def plan(page):
    return json.loads(unquote(page.url.split("#")[1]))


def test_every_algorithm_has_a_map_with_its_real_walk(page, address):  # noqa: F811
    catalog = page.request.get(f"{address}catalog").json()
    model = next(m for m in catalog["models"] if m["name"] == "himmelblau")
    labels = [
        a["label"]
        for a in catalog["algorithms"]
        if a["name"] in model["algorithms"] and a["name"] != "OwnRule"
    ]
    shown = page.locator("#names button").evaluate_all("(all) => all.map((one) => one.title)")
    assert shown == labels and len(shown) > 30

    asked = []
    page.on("request", lambda request: asked.append(request))
    page.fill("#start0", "1")
    page.press("#start0", "Tab")
    settled(page)
    walk = next(
        r.post_data_json
        for r in asked
        if r.url.endswith("run_simulation") and r.post_data_json["algorithm"] == "Adam"
    )
    assert walk["start"] == [1, -4]
    run = page.request.post(f"{address}run_simulation", data=walk).json()
    page.locator("#names button", has_text=re.compile("^Adam(converged|[0-9])")).click()
    expect(page.locator("#chosen-name")).to_have_text("Adam")
    expect(page.locator("#about")).to_contain_text(f"{run['steps']} of {run['steps']}")
    # The numbers beside the maps are those of the last place of the walk.
    shown = page.locator("#about dt:text-is('w₀') + dd").inner_text().replace("−", "-")
    assert float(shown) == pytest.approx(run["w0"][-1], rel=1e-5)


def test_the_same_work_is_another_race_than_the_same_steps(page):
    by_steps = list(arrived(page))
    page.locator("label", has_text="Same evaluations").click()
    at_the_end(page)
    by_work = list(arrived(page))
    assert set(by_steps) == set(by_work) and by_steps != by_work
    # A step of a swarm asks for many costs, one of gradient descent for one slope.
    assert by_steps.index("Differential evolution") < by_steps.index("Momentum")
    assert by_work.index("Differential evolution") > by_work.index("Momentum")
    # At the start nobody has looked anywhere.
    page.click("#reset")
    expect(page.locator("#now")).to_have_text("0 evaluations")
    expect(page.locator("#scores strong").first).to_have_text(re.compile("^0 of"))


def test_a_press_on_a_map_moves_the_start_of_all(page):
    box = page.locator("#race").bounding_box()
    page.mouse.click(box["x"] + 60, box["y"] + 60)
    page.wait_for_function("!location.href.includes('-0.5%2C-4')")
    settled(page)
    start = plan(page)["start"]
    assert start != [-0.5, -4] and all(abs(w) < 5 for w in start)
    page.reload()
    settled(page)
    assert plan(page)["start"] == start


EXAMPLES = {
    "Four equal minima": lambda found: (
        len(found) >= 30
        and max(found["Newton's method"], found["BFGS"], found["Trust region"]) < 12
    ),
    "Many local minima": lambda found: (
        set(found) == {"Differential evolution", "Bayesian optimization"}
    ),
    "Rosenbrock valley": lambda found: (
        found["Newton's method"] == 5 and "Gradient descent" not in found
    ),
    "Learning rate ten times too high": lambda found: (
        "Rprop" in found and "Gradient descent" not in found
    ),
    "Rastrigin-type function": lambda found: (
        set(found) == {"Particle swarm", "Differential evolution", "Genetic algorithm"}
    ),
}


@pytest.mark.parametrize("example", EXAMPLES)
def test_the_examples_show_what_they_say(page, example):
    page.select_option("#example", label=example)
    expect(page.locator("#example-text")).not_to_have_text("")
    settled(page)
    at_the_end(page)
    assert EXAMPLES[example](arrived(page))


def test_a_formula_of_ones_own_and_its_way_into_space(page):
    page.select_option("#surface-of", "own")
    page.fill("#formula", "w0^2 + 3 w1^2")
    page.press("#formula", "Enter")
    page.wait_for_function("location.href.includes('3%20w1')")
    settled(page)
    page.fill("#formula", "w0^2 + (")
    page.press("#formula", "Enter")
    expect(page.locator("#problem")).not_to_be_empty()
    settled(page)
    page.locator("#names button", has_text="Particle swarm").click()
    page.click("#open3d")
    # It opens in the lab, with the formula and the algorithm that were chosen.
    inside = page.locator("#screens .full iframe").content_frame
    expect(inside.locator("#numbers .top")).to_have_text("Particle swarm", timeout=30_000)
    assert inside.locator("#own-formula").input_value() == "w0^2 + 3 w1^2"


def test_an_address_with_nonsense_is_no_problem(page, address):  # noqa: F811
    nonsense = {"rate": 1e9, "steps": 2.5, "surface": "none", "schedule": 3, "start": ["a", None]}
    page.goto(alone(f"{address}race.html#{quote(json.dumps(nonsense))}"))
    page.reload()
    settled(page)
    assert (plan(page)["rate"], plan(page)["steps"]) == (1, 300)


def test_the_race_can_be_saved_as_a_video(page):
    page.select_option("#speed", "5")
    saved(page, page.locator("#film").click)


def test_a_phone_shows_the_maps_without_scrolling_sideways(browser, address):  # noqa: F811
    context = browser.new_context(
        viewport={"width": 390, "height": 760}, has_touch=True, is_mobile=True
    )
    page = context.new_page()
    page.add_init_script(SEEN)
    page.goto(alone(f"{address}race.html"))
    settled(page)
    assert page.evaluate("document.documentElement.scrollWidth") <= 390
    assert page.locator("#names button").first.bounding_box()["width"] > 100
    context.close()
