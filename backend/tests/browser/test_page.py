"""Uses the web client the way a person does, in a real browser.

pip install -r requirements-browser.txt && playwright install chromium
pytest tests/browser
"""

import math
import os
import re
import threading
from base64 import b64decode, b64encode
from colorsys import rgb_to_hsv
from contextlib import contextmanager
from itertools import pairwise

import numpy as np
import pytest
from playwright.sync_api import expect, sync_playwright
from werkzeug.serving import make_server

from app import create_app

# Somebody who has been here before. The tour of a first visit has its own tests.
SEEN = """localStorage.setItem("intro", "seen");
for (const page of ["two-numbers", "whole-network", "learning-agent",
    "side-by-side", "finding-groups", "diffusion", "two-rivals", "attention",
    "all-algorithms", "drawing-borders", "playground", "physics"])
    localStorage.setItem(`tour-${page}`, "seen");
for (const lab of ["curves", "nearness", "dimensions", "memory", "making", "patterns", "tables",
    "tracking", "bandits", "world", "ties", "digits", "unusual", "meaning", "forecast",
    "astray", "family", "law", "energy", "flow", "balance", "doubt", "operator", "chaos",
    "twice", "offspring", "ants", "swarms", "zoo", "genes", "together", "formula",
    "growing", "front", "newness", "arms", "rules", "forgetting", "fooled", "pruning",
    "sampling", "quick", "asking", "alike", "teacher"])
    localStorage.setItem(`tour-lab-${lab}`, "seen");"""


def alone(place):
    """The address at which a page shows itself. Without this the lab opens and shows the page."""
    front, mark, plan = place.partition("#")
    return f"{front}{'&' if '?' in front else '?'}alone{mark}{plan}"


def inside(page):
    """The simulation that the lab shows as large as the window."""
    return page.wait_for_selector("#screens .full iframe", timeout=30_000).content_frame()


@pytest.fixture(scope="module")
def address():
    server = make_server("127.0.0.1", 0, create_app(), threaded=True)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    yield f"http://127.0.0.1:{server.port}/"
    server.shutdown()
    thread.join()


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=os.environ.get("CHROMIUM"),
            args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
        )
        yield browser
        browser.close()


@contextmanager
def opened(browser, address, **settings):
    page = browser.new_page(**{"viewport": {"width": 1440, "height": 900}} | settings)
    page.add_init_script(SEEN)
    problems = []
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.goto(alone(address))
    ready(page)
    yield page
    page.close()
    assert not problems


def ready(page):
    page.wait_for_function(
        "!document.body.hasAttribute('aria-busy') && document.querySelector('#numbers .run')"
    )


@pytest.fixture
def page(browser, address):
    with opened(browser, address) as page:
        yield page


def test_playback(page):
    now = page.locator("#now")
    expect(now).to_have_text("300 of 300")
    page.click("#reset")
    expect(now).to_have_text("0 of 300")
    page.click("#step")
    page.click("#step")
    page.click("#back")
    expect(now).to_have_text("1 of 300")
    page.select_option("#speed", "120")
    page.click("#play")
    expect(page.locator("#play")).to_have_attribute("aria-label", "Play", timeout=15_000)
    expect(now).to_have_text("300 of 300")


def test_comparing_and_reloading(page):
    for count in (3, 4):
        page.click("#add")
        ready(page)
        expect(page.locator(".walker")).to_have_count(count)
    expect(page.locator("#add")).to_be_hidden()
    expect(page.locator("#company .plus")).to_be_hidden()
    page.locator(".remove").first.click()
    ready(page)
    expect(page.locator("#numbers .run")).to_have_count(3)
    before = page.locator("#numbers").inner_text()
    page.reload()
    ready(page)
    assert page.locator("#numbers").inner_text() == before


def test_the_plus_in_the_picture_brings_an_algorithm(page):
    names = page.locator("#company li")
    expect(names).to_have_count(2)
    page.locator("#company .plus select").select_option("Adam")
    ready(page)
    expect(names).to_have_count(3)
    expect(names.last).to_contain_text("Adam")
    expect(page.locator("#numbers .run")).to_have_count(3)
    expect(page.locator(".walker").last.locator("select").first).to_have_value("Adam")
    names.first.get_by_role("button").click()
    ready(page)
    expect(page.locator(".walker")).to_have_count(2)
    expect(names).to_have_count(2)


def test_the_log_leads_to_every_step(page):
    page.click("#tab-log")
    now, here = page.locator("#now"), page.locator("#log [aria-current] td")
    expect(here.first).to_have_text("300")
    expect(here.first).to_be_in_viewport()
    page.evaluate("document.querySelector('#panel-log .scroll').scrollTop = 0")
    row = page.locator("#log tr[data-row='7']")
    row.locator("[data-run='1']").first.click()
    expect(now).to_have_text("7 of 300")
    expect(here.first).to_have_text("7")
    # The numbers in the picture are those of the row.
    note = page.locator(".step-note.on")
    expect(note).to_contain_text("step 7")
    exact, shown = (
        float(part.inner_text().replace("−", "-"))
        for part in (row.locator("[data-run='1']").first, note.locator("b span").first)
    )
    assert shown == pytest.approx(exact, rel=1e-3)
    row.locator("button").focus()
    page.keyboard.press("ArrowDown")
    expect(now).to_have_text("8 of 300")
    expect(note).to_contain_text("step 8")
    page.click("#back")
    expect(here.first).to_have_text("7")
    expect(note).to_contain_text("step 7")


def on_the_way(page, part=0.0):
    """A point of the screen where a step has its dot: the canvas says so with its hand."""
    box = page.locator("#surface").bounding_box()
    for row in range(int(140 + part * 200), int(box["height"]) - 130, 12):
        for column in range(80, int(box["width"]) - 180, 12):
            at = box["x"] + column, box["y"] + row
            page.mouse.move(*at)
            if page.locator("#surface.on-step").count():
                return at
    raise AssertionError("There is no step to click")


def test_the_mouse_near_a_step_shows_its_numbers(page):
    near = page.locator(".near-step")
    page.click("#reset")
    page.click("#step")
    page.mouse.move(5, 5)
    rest(page)
    expect(near).to_have_count(0)
    at = on_the_way(page)
    expect(near).to_have_count(1)
    assert re.match(r"step [01]\n[−\d.]+\n[−\d.]+$", near.inner_text())
    # The nearer, the clearer, and never quite solid.
    clear = "(one) => Number(one.style.opacity)"
    on = near.evaluate(clear)
    page.mouse.move(at[0] - 30, at[1])
    assert 0 < near.evaluate(clear) < on <= 0.8
    page.mouse.move(*at)
    # A click shows the same with its cost, and not twice.
    page.mouse.click(*at)
    expect(page.locator(".step-note.on")).to_have_count(1)
    page.mouse.move(at[0] + 1, at[1])
    expect(near).to_have_count(0)
    page.keyboard.press("Escape")
    page.mouse.move(*at)
    expect(near).to_have_count(1)
    page.mouse.move(5, 5)
    expect(near).to_have_count(0)
    # The camera alone brings no numbers, however near it is.
    page.mouse.move(*at)
    for _ in range(9):
        page.mouse.wheel(0, -200)
    page.mouse.move(5, 5)
    rest(page)
    expect(near).to_have_count(0)


def test_a_click_on_a_step_shows_its_numbers(page):
    note = page.locator(".step-note.on .step-words")
    page.click("#reset")
    page.click("#step")
    rest(page)
    expect(note).to_have_count(0)
    at = on_the_way(page)
    page.mouse.click(*at)
    expect(note).to_have_count(1)
    assert re.match(r"step [01]\n[−\d.]+\n[−\d.]+\ncost [\d.]+$", note.inner_text())
    # It says what the backend has calculated, as the list of the start does.
    if note.inner_text().startswith("step 0"):
        start = page.input_value("#start0").replace("-", "−")
        assert note.locator("b span").first.inner_text() == start
    page.keyboard.press("Escape")
    expect(note).to_have_count(0)
    page.mouse.click(*at)
    expect(note).to_have_count(1)
    # To turn the picture is no click. One beside every step closes the numbers.
    page.mouse.move(at[0] + 60, at[1] + 60)
    page.mouse.down()
    page.mouse.move(at[0] + 90, at[1] + 70, steps=4)
    page.mouse.up()
    expect(note).to_have_count(1)
    box = page.locator("#surface").bounding_box()
    page.mouse.click(box["x"] + 20, box["y"] + box["height"] / 2)
    expect(note).to_have_count(0)


def test_start_on_the_surface(page):
    before = page.input_value("#start0")
    box = page.locator("#surface").bounding_box()
    page.mouse.dblclick(box["x"] + box["width"] / 2, box["y"] + box["height"] * 0.3)
    page.wait_for_function("old => document.getElementById('start0').value !== old", arg=before)
    ready(page)
    for tab in ("2D map", "Linear"):
        page.locator("#stage label", has_text=tab).click()


def test_learning_rates(page):
    page.click("#tab-rates")
    page.click("#try")
    points = page.locator("#rates circle[fill=transparent]")
    expect(points).to_have_count(25)
    before = page.locator("#walkers input").first.input_value()
    points.nth(3).click()
    ready(page)
    assert page.locator("#walkers input").first.input_value() != before


def test_model_follows_the_data(page):
    page.select_option("#pattern", "classes")
    expect(page.locator("#model")).to_have_value("logistic_regression")
    expect(page.locator("#message")).to_contain_text("cannot be trained on this data")
    ready(page)


def test_own_table(page):
    rows = [
        f"{100 + 7 * i};x;{3 + 0.05 * i + math.sin(i):.3f}".replace(".", ",") for i in range(50)
    ]
    content = "\n".join(["km;note;litres", *rows]).encode()
    page.click("text=Import CSV")
    page.set_input_files("#file", {"name": "t.csv", "mimeType": "text/csv", "buffer": content})
    expect(page.locator("#x-column")).to_have_value("km")
    expect(page.locator("#y-column")).to_have_value("litres")
    ready(page)
    page.select_option("#y-column", "note")
    expect(page.locator("#message")).to_contain_text("No number")


def test_saved_steps_hold_every_step(page):
    page.click("#tab-log")
    with page.expect_download() as download:
        page.click("#save")
    lines = download.value.path().read_text().splitlines()
    assert len(lines) == 302
    assert lines[0].startswith('step,"Gradient descent epoch","Gradient descent w0"')


def test_small_screens_do_not_scroll_sideways(browser, address):
    for width in (360, 700, 1000):
        with opened(browser, address, viewport={"width": width, "height": 800}) as page:
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def test_walking_from_many_starts(page):
    page.select_option("#model", "himmelblau")
    ready(page)
    page.click("#tab-starts")
    page.click("#walk-all")
    expect(page.locator(".map")).to_have_count(2, timeout=20000)
    ready(page)
    expect(page.locator(".map").first).to_contain_text("100 % arrive")
    assert page.locator(".map").first.locator("rect").count() == 144

    # A click on the first tile, the upper left one, starts there.
    page.locator(".map").first.locator("svg").click(position={"x": 6, "y": 6})
    ready(page)
    assert page.input_value("#start0").startswith("-4.58")
    assert page.input_value("#start1").startswith("4.58")
    expect(page.locator(".map")).to_have_count(2)

    # A map of settings that are no longer there would mislead.
    page.locator(".walker input").first.fill("0.001")
    page.locator(".walker input").first.press("Tab")
    ready(page)
    expect(page.locator(".map")).to_have_count(1)


def test_models_without_a_surface(page):
    page.click("#tab-others")
    page.click("#search")
    expect(page.locator("#others-note")).to_contain_text("lowest validation error")
    ready(page)
    title = page.locator("#other-fit .title").last
    before = title.text_content()
    page.locator("#errors circle[fill=transparent]").first.click()
    expect(title).to_have_text("Target y with number of neighbours k 1")
    assert before != "Target y with number of neighbours k 1"

    # The answer belongs to one dataset and one model.
    page.select_option("#other", "random_forest")
    expect(page.locator("#errors *")).to_have_count(0)
    page.click("#search")
    expect(page.locator("#others-note")).to_contain_text("Depth", timeout=20000)
    page.select_option("#pattern", "classes")
    ready(page)
    expect(page.locator("#errors *")).to_have_count(0)


def test_the_next_step_against_the_steepest_way_down(page):
    page.click("#reset")
    # Plain gradient descent never turns off, momentum does as soon as it has a memory.
    for _ in range(3):
        page.click("#step")
    turns = page.locator("#numbers dd:nth-of-type(3)").all_text_contents()
    assert turns[0] == "0.0°"
    assert float(turns[1].rstrip("°")) > 1
    expect(page.locator(".walker .formula").first).to_have_text("w ← w − η · g")


def test_one_line_says_what_each_method_was_checked_against(page):
    line = page.locator("#checked")
    page.locator("#walkers .remove").last.click()
    page.locator("#walkers select").first.select_option("Adam")
    expect(line).to_have_text("Adam: checked against PyTorch 2.16, to 9 digits.")
    link = line.locator("a").get_attribute("href")
    assert "/docs/validation.md#algorithm-" in link
    page.locator("#walkers select").first.select_option("RandomSearch")
    expect(line).to_have_text(
        "Random search: checked against the noncentral chi-square CDF in SciPy: "
        "one-step probabilities on a spherical quadratic."
    )
    link = line.locator("a").get_attribute("href")
    assert link.endswith("/docs/validation.md#algorithm-randomsearch")


@pytest.mark.parametrize(
    "place, words",
    [
        ("lab.html?page=memory", "PyTorch"),
        ("lab.html?page=swarms", "Clerc and Kennedy"),
        ("lab.html?page=bandits", "checked against"),
        ("clusters.html", "scikit-learn"),
        ("borders.html", "libsvm"),
        ("diffusion.html", "PyTorch"),
        ("race.html", "exact fractions"),
        ("maze.html", "linear programming"),
    ],
)
def test_the_other_pages_say_it_too(page, address, place, words):
    page.goto(alone(address + place))
    line = page.locator("#checked")
    expect(line).to_contain_text(words, ignore_case=True, timeout=60_000)
    assert "/docs/validation.md#" in line.locator("a").first.get_attribute("href")


def test_a_removed_algorithm_while_the_backend_is_slow(page):
    """The numbers belong to the walkers they were made with, not to the present ones."""
    page.route("**/run_simulation", lambda route: None)
    page.locator(".remove").first.click()
    expect(page.locator(".walker")).to_have_count(1)
    page.click("#reset")
    page.click("#step")
    expect(page.locator("#numbers .run")).to_have_count(2)
    expect(page.locator("#numbers .run").first).to_contain_text("Gradient descent")


def test_an_unusable_value_does_not_come_back_after_a_reload(page):
    page.fill("#samples", "")
    page.press("#samples", "Tab")
    page.fill("#noise", "0.4")
    page.press("#noise", "Tab")
    page.evaluate("history.replaceState(null, '', location.hash.replace('%22200%22', '%22%22'))")
    page.reload()
    ready(page)
    assert page.input_value("#samples") == "200"


def test_a_look_at_the_import_keeps_the_start(page):
    before = page.input_value("#start0")
    page.locator("label:has([value=import])").click()
    page.locator(".walker input").first.fill("0.02")
    page.locator(".walker input").first.press("Tab")
    ready(page)
    assert page.input_value("#start0") == before
    expect(page.locator("#message")).to_have_text("")


def test_an_older_link_keeps_all_its_walks(page, address):
    page.select_option("#example", label="Ill-conditioned valley")
    ready(page)
    expect(page.locator(".walker")).to_have_count(3)
    # Links from before the ground was yellow and red say "--run-2" where new ones say "--way-2".
    older = page.url.replace("--way-", "--run-")
    assert older != page.url
    # A place of the same site without pictures, whose loading would be broken off.
    page.goto(f"{address}health")
    page.goto(older)
    ready(page)
    expect(page.locator(".walker")).to_have_count(3)


@pytest.mark.parametrize(
    ("example", "endings"),
    [
        ("Three learning rates", ["Not converged", "Not converged", "Not converged"]),
        (
            "Ill-conditioned valley",
            ["Not converged", "Converged", "Converged to the global minimum, step 1"],
        ),
        ("Local model of a step", ["Not converged", "Converged to the global minimum, step 6"]),
        ("Stuck in a local minimum", ["Stuck", "Converged", "Stuck"]),
        ("Escaping a saddle point", ["Not converged", "Converged"]),
        ("Batch size 1, 16 and 200", ["Not converged", "Not converged", "Converged"]),
        ("Rosenbrock valley", ["Not converged", "Converged", "Converged"]),
        ("Loss surface of a small network", ["Not converged", "Converged", "Converged"]),
    ],
)
def test_an_example_shows_what_its_text_says(page, example, endings):
    page.select_option("#example", label=example)
    expect(page.locator("#example-text")).not_to_have_text("", timeout=30000)
    ready(page)
    page.click("#play")
    page.locator("#time").press("End")
    states = page.locator("#numbers .status")
    expect(states).to_have_count(len(endings))
    for i, ending in enumerate(endings):
        expect(states.nth(i)).to_contain_text(ending)

    page.click("#random")
    ready(page)
    expect(page.locator("#example-text")).to_have_text("")


def test_the_backend_has_forgotten_the_data(page, address):
    # It keeps the 50 newest datasets. A restart has the same effect.
    for _ in range(50):
        page.request.post(f"{address}generate_data", data={"pattern": "line", "samples": 10})
    before = page.locator("#numbers").text_content()
    page.fill("#start0", "0.5")
    page.press("#start0", "Tab")
    ready(page)
    expect(page.locator("#message")).to_have_text("")
    assert page.locator("#numbers").text_content() != before


def test_an_own_function(page):
    page.select_option("#model", "own")
    ready(page)
    # Without x, the function is the cost itself.
    expect(page.locator("#own-loss-part")).to_be_hidden()
    page.fill("#own-formula", "np.exp(w_0")
    expect(page.locator("#own-problem")).to_contain_text("')' is missing")
    page.fill("#own-formula", "(w_0 - m)**2 + 2 w1^2 + c")
    expect(page.locator("#own-problem")).to_be_empty()
    expect(page.locator("#own-read")).to_contain_text("cost = (w0 − m)² + 2·w1² + c")
    page.fill("#own-formula", "(w0 - m)^2 + 2 * w1^2 + c")
    page.press("#own-formula", "Enter")
    expect(page.locator(".parameter")).to_have_count(2)
    ready(page)
    lowest = page.locator("#about dd")
    expect(lowest.nth(0)).to_have_text("1")
    expect(lowest.nth(1)).to_have_text("1, 0")

    # A parameter changes the surface, and with it everything that is measured on it.
    page.fill("[aria-label='Value of m']", "-2")
    page.press("[aria-label='Value of m']", "Tab")
    expect(lowest.nth(1)).to_have_text("−2, 0")
    slider = page.locator("[aria-label='Parameter c']")
    slider.press("End")
    expect(lowest.nth(0)).to_have_text("2")
    ready(page)

    before = page.locator("#numbers").inner_text()
    page.reload()
    ready(page)
    assert page.locator("#numbers").inner_text() == before
    assert page.input_value("#own-formula") == "(w0 - m)^2 + 2 * w1^2 + c"


def test_an_own_function_that_learns_from_data(page):
    page.select_option("#model", "own")
    ready(page)
    page.select_option("#own-begin", label="Sine wave")
    expect(page.locator("#own-loss-part")).to_be_visible()
    ready(page)
    expect(page.locator("#fit-figure")).to_be_visible()
    page.select_option("#own-losses", label="Absolute error")
    expect(page.locator("#own-loss")).to_have_value("abs(p - y)")
    ready(page)
    page.select_option("#pattern", "classes")
    ready(page)
    expect(page.locator("#model")).to_have_value("own")


def test_a_wrong_function_is_explained_and_forgotten(page):
    page.select_option("#model", "own")
    ready(page)
    page.fill("#own-formula", "w0 *")
    page.press("#own-formula", "Enter")
    expect(page.locator("#own-problem")).to_contain_text("ends too early")
    page.reload()
    ready(page)
    expect(page.locator("#own-problem")).to_have_text("")
    page.click("#own-random")
    expect(page.locator(".parameter").nth(2)).to_be_visible()
    ready(page)
    page.select_option("#model", "himmelblau")
    ready(page)
    expect(page.locator("#own")).to_be_hidden()


def test_the_backend_has_forgotten_the_function(page, address):
    page.select_option("#model", "own")
    ready(page)
    for i in range(200):
        window = {"w0": [-1, 1], "w1": [-1, 1]}
        page.request.post(
            f"{address}define_function", data={"formula": f"w0+{i}", "window": window}
        )
    page.fill("#start0", "0.5")
    page.press("#start0", "Tab")
    ready(page)
    expect(page.locator("#message")).to_have_text("")
    expect(page.locator("#numbers .run").first).to_be_visible()


def test_looking_through_the_surface(page):
    marks = page.locator("#labels span")
    expect(marks.filter(has_text="cost")).to_have_count(1)
    before = page.locator("#surface").screenshot()
    page.click("text=Opaque")
    page.wait_for_timeout(300)
    assert page.locator("#surface").screenshot() != before
    # A map has no height, so there is nothing to look through and no cost axis.
    page.click("text=2D map")
    expect(page.locator("#look")).to_be_hidden()
    expect(marks.filter(has_text="cost")).to_have_count(0)
    page.click("text=3D surface")
    page.click("text=Transparent")
    expect(marks.filter(has_text="cost")).to_have_count(1)


def test_the_log_by_epoch(page):
    page.locator(".walker select").first.select_option("StochasticGradientDescent")
    ready(page)
    page.click("#tab-log")
    page.click("text=Every epoch")
    # 200 points, 16 at a time: 13 steps are one epoch, and 300 steps are 23 and a part.
    expect(page.locator("#log th").first).to_have_text("Epoch")
    expect(page.locator("#numbers .status").first).to_contain_text("epoch 23.1")
    page.locator("#time").evaluate("e => { e.value = 26; e.dispatchEvent(new Event('input')) }")
    first = page.locator("#log tr[data-row='2'] td")
    expect(first.first).to_have_text("2")
    expect(page.locator("#log [aria-current] td").first).to_have_text("2")
    shown = page.locator("#numbers .value").first.text_content().split()[0]
    expect(first.nth(3)).to_have_text(shown)
    page.select_option("#model", "himmelblau")
    ready(page)
    expect(page.locator("#log-by")).to_be_hidden()


def test_data_from_an_own_formula(page):
    expect(page.locator("#data-formula")).to_be_hidden()
    page.select_option("#pattern", "own")
    ready(page)
    page.fill("#data-formula", "2 * sin(3 x)")
    page.press("#data-formula", "Tab")
    ready(page)
    page.select_option("#model", "own")
    ready(page)
    page.select_option("#own-begin", label="Sine wave")
    ready(page)
    # The surface knows the rule behind the data: w1 sin(w0 x) with w0 = 3 and w1 = 2.
    lowest = page.locator("#about dd").nth(1).text_content().replace("−", "-").split(", ")
    assert [abs(float(w)) for w in lowest] == pytest.approx([3, 2], abs=0.1)
    before = page.locator("#numbers").inner_text()
    page.reload()
    ready(page)
    assert page.locator("#numbers").inner_text() == before
    expect(page.locator("#data-formula")).to_be_visible()


def test_the_cost_by_epoch(page):
    expect(page.locator("#cost-by")).to_be_hidden()
    page.locator(".walker select").first.select_option("StochasticGradientDescent")
    ready(page)
    page.locator("#cost-by span").last.click()
    expect(page.locator("#cost .title").first).to_have_text("Epoch")


def test_an_own_rule(page):
    page.locator(".walker select").first.select_option("OwnRule")
    ready(page)
    page.select_option("[aria-label='Start from a rule']", label="Momentum")
    ready(page)
    expect(page.locator(".walker").first.locator("input")).to_have_count(2)
    # The same numbers as the built-in momentum next to it give the same walk.
    for name, value in {"rate": "0.04", "m": "0.9"}.items():
        page.get_by_label(name, exact=True).fill(value)
        page.get_by_label(name, exact=True).press("Tab")
        ready(page)
    costs = page.locator("#numbers .value").all_text_contents()
    assert costs[0] == costs[1]

    # What was understood shows while one types, and before the rule is used.
    read = page.locator(".walker .read")
    page.fill("[aria-label='Update rule']", "theta -= lr * grad")
    expect(read).to_contain_text("w = w − lr·g")
    expect(read).to_contain_text("(your grad)")
    expect(read).to_contain_text("It moves downhill.")
    page.fill("[aria-label='Update rule']", "w = w - 0.1 ")
    page.click(".walker .words summary")
    page.locator(".walker .words button", has_text="sign").click()
    page.keyboard.type("g")
    assert page.input_value("[aria-label='Update rule']") == "w = w - 0.1 sign(g)"
    page.fill("[aria-label='Update rule']", "w = w - lr grda")
    expect(read).to_contain_text("Did you mean grad?")

    page.fill("[aria-label='Update rule']", "w = w - rate")
    page.press("[aria-label='Update rule']", "Tab")
    expect(page.locator(".walker").first.locator("input")).to_have_count(1)
    ready(page)
    before = page.locator("#numbers").inner_text()
    page.reload()
    ready(page)
    assert page.locator("#numbers").inner_text() == before
    page.fill("[aria-label='Update rule']", "v = g")
    page.press("[aria-label='Update rule']", "Tab")
    expect(page.locator("#message")).to_contain_text("starts with w =")


def box_of(page, text):
    return page.locator("#labels span", has_text=text).first.bounding_box()


def stop(page):
    """End the playback if it still runs. It could end by itself between a look and a click."""
    page.evaluate("document.querySelector('#play[aria-label=Pause]')?.click()")


def apart(page, *pictures):
    """The largest difference between two screenshots: 0 for the same, 255 for black and white."""
    return page.evaluate(
        """async (pictures) => {
            const [one, other] = await Promise.all(pictures.map(async (text) => {
                const image = new Image();
                image.src = `data:image/png;base64,${text}`;
                await image.decode();
                const pen = new OffscreenCanvas(image.width, image.height).getContext("2d");
                pen.drawImage(image, 0, 0);
                return pen.getImageData(0, 0, image.width, image.height).data;
            }));
            if (one.length !== other.length) return 255;
            return one.reduce((most, value, k) => Math.max(most, Math.abs(value - other[k])), 0);
        }""",
        [b64encode(picture).decode() for picture in pictures],
    )


# Of 255. Under a half transparent panel the browser may round a colour differently, by up to 3.
SAME = 4


def difference(page, *pictures):
    """Where two screenshots differ, in words for somebody who cannot see them."""
    return page.evaluate(
        """async ([pictures, same]) => {
            const [one, other] = await Promise.all(pictures.map(async (text) => {
                const image = new Image();
                image.src = `data:image/png;base64,${text}`;
                await image.decode();
                const { width, height } = image;
                const pen = new OffscreenCanvas(width, height).getContext("2d");
                pen.drawImage(image, 0, 0);
                return { width, height, data: pen.getImageData(0, 0, width, height).data };
            }));
            const { width, height } = one;
            if (width !== other.width || height !== other.height)
                return `${width} x ${height}, before ${other.width} x ${other.height}`;
            let points = 0, most = 0, [left, top, right, bottom] = [width, height, 0, 0];
            for (let k = 0; k < one.data.length; k++) {
                const far = Math.abs(one.data[k] - other.data[k]);
                if (far <= same) continue;
                const x = (k >> 2) % width, y = Math.floor((k >> 2) / width);
                points++;
                most = Math.max(most, far);
                [left, top] = [Math.min(left, x), Math.min(top, y)];
                [right, bottom] = [Math.max(right, x), Math.max(bottom, y)];
            }
            return `${points} values, by up to ${most}, `
                + `from ${left}, ${top} to ${right}, ${bottom} of ${width} x ${height}`;
        }""",
        [[b64encode(picture).decode() for picture in pictures], SAME],
    )


def shows(canvas, picture):
    """Wait until it is the one from before. A slow machine takes its time."""
    # The sign of the last switch shows as long as the pointer or the keyboard is there.
    canvas.page.mouse.move(0, 0)
    canvas.page.evaluate("document.activeElement.blur()")
    for _ in range(50):
        if apart(canvas.page, canvas.screenshot(), picture) <= SAME:
            return
        canvas.page.wait_for_timeout(200)
    where = difference(canvas.page, canvas.screenshot(), picture)
    raise AssertionError(f"The picture is another one: {where}")


def rest(page):
    """Wait until the picture stands still."""
    page.evaluate(
        """async () => {
            const where = () => document.querySelector("#labels").innerHTML;
            for (let before; before !== where(); ) {
                before = where();
                await new Promise((done) => setTimeout(done, 400));
                // A busy computer may not have drawn anything new in that time.
                for (let k = 0; k < 10; k++) await new Promise(requestAnimationFrame);
            }
        }"""
    )


def test_settings_of_a_model_change_the_surface(page):
    about = page.locator("#about")
    before, address = about.inner_text(), page.url
    expect(page.locator("#model-defaults")).to_be_disabled()
    expect(page.get_by_label("Threshold δ", exact=True)).to_have_count(0)
    page.get_by_label("Loss", exact=True).select_option("robust")
    ready(page)
    page.get_by_label("Threshold δ", exact=True).fill("0.2")
    page.get_by_label("Threshold δ", exact=True).press("Tab")
    ready(page)
    page.get_by_label("Penalty λ (L2), slider").fill("0.5")
    ready(page)
    assert page.get_by_label("Penalty λ (L2)", exact=True).input_value() == "1.25"
    expect(page.locator("#formula")).to_contain_text("0.625 (w₀² + w₁²)")
    changed = about.inner_text()
    assert changed != before
    page.reload()
    ready(page)
    assert about.inner_text() == changed
    page.click("#model-defaults")
    ready(page)
    assert about.inner_text() == before
    assert page.url == address


def test_every_model_shows_its_settings(page):
    for model, setting, value in (
        ("neuron", "Bias b", "1.5"),
        ("rosenbrock", "Steepness of the walls b", "60"),
        ("network", "Neurons", "3"),
    ):
        page.select_option("#model", model)
        ready(page)
        before = page.locator("#formula").inner_text()
        page.get_by_label(setting, exact=True).fill(value)
        page.get_by_label(setting, exact=True).press("Tab")
        ready(page)
        assert page.locator("#formula").inner_text() != before
    page.select_option("#model", "neuron")
    ready(page)
    assert page.get_by_label("Bias b", exact=True).input_value() == "1.5"


def test_the_start_follows_its_sliders(page):
    page.get_by_label("Start, w0").fill("0.25")
    ready(page)
    page.click("#reset")
    start = float(page.input_value("#start0"))
    shown = page.locator("#numbers dd").nth(3).inner_text().replace("−", "-")
    assert float(shown) == pytest.approx(start)


def test_moving_through_the_space(page):
    rest(page)
    home = box_of(page, "minimum")
    page.locator("#surface").focus()
    # Short presses. On a busy computer a held key moves the label out of the picture.
    for _ in range(100):
        page.keyboard.press("d", delay=100)
        rest(page)
        if box_of(page, "minimum")["x"] < home["x"] - 5:
            break
    assert box_of(page, "minimum")["x"] < home["x"] - 5
    page.click("[data-place=whole]")
    rest(page)
    assert box_of(page, "minimum")["x"] == pytest.approx(home["x"], abs=2)
    # The place under the pointer stays there while the wheel brings it closer.
    page.mouse.move(home["x"] + home["width"] / 2, home["y"] - 20)
    for _ in range(4):
        page.mouse.wheel(0, -100)
    rest(page)
    near = box_of(page, "minimum")
    assert abs(near["x"] - home["x"]) < 60
    page.click("#follow")
    expect(page.locator("#follow")).to_have_attribute("aria-pressed", "true")
    rest(page)
    page.click("[data-place=whole]")
    expect(page.locator("#follow")).to_have_attribute("aria-pressed", "false")
    rest(page)
    assert box_of(page, "minimum")["x"] == pytest.approx(home["x"], abs=2)


def test_heights_go_from_red_to_violet(page):
    light = page.evaluate(
        """async () => {
          const { cssLight, wavelengthAt } = await import("/js/core/spectrum.js");
          const depths = Array.from({ length: 13 }, (_, k) => k / 12);
          return {
            nm: depths.map(wavelengthAt),
            colours: depths.map((depth) => cssLight(depth).match(/\\d+/g).map(Number)),
          };
        }"""
    )
    assert light["nm"][0] == 700 and light["nm"][-1] == 400
    assert light["nm"] == sorted(light["nm"], reverse=True)
    # Red, orange, yellow, green, blue and violet follow each other, and none is left out.
    # Counted from pink, so that no red falls behind violet.
    hues = [(360 * rgb_to_hsv(*c)[0] + 30) % 360 for c in light["colours"]]
    assert hues == sorted(hues)
    assert hues[0] < 35 and 285 < hues[-1] < 315
    assert max(b - a for a, b in pairwise(hues)) < 80

    # Each look shows the whole scale, also where nearly all of the surface lies high or low.
    scale = page.locator("#depth-scale span")
    for example in ("Stuck in a local minimum", "Rosenbrock valley"):
        page.select_option("#example", label=example)
        ready(page)
        for _ in range(2):
            expect(scale.first).to_contain_text("700 nm")
            expect(scale.last).to_contain_text("400 nm")
            page.locator("#theme").click()
    spread = page.evaluate(
        """async () => {
          const { spread } = await import("/js/core/spectrum.js");
          // A narrow valley in a high plain: nine places of ten lie at the top.
          const tone = spread(Array.from({ length: 1000 }, (_, k) => (k < 100 ? k / 100 : 1)));
          return Array.from({ length: 21 }, (_, k) => tone(k / 20));
        }"""
    )
    assert spread[0] == pytest.approx(1) and spread[-1] == pytest.approx(0)
    assert spread == sorted(spread, reverse=True)


def test_depth_colours_can_be_switched_off(page):
    rest(page)
    canvas = page.locator("#surface")
    coloured = canvas.screenshot()
    expect(page.locator("#depth-scale")).to_be_visible()
    page.locator("label:has(#depth)").click()
    expect(page.locator("#depth-scale")).to_be_hidden()
    rest(page)
    assert apart(page, canvas.screenshot(), coloured) > 50
    page.locator("label:has(#depth)").click()
    shows(canvas, coloured)


@pytest.mark.parametrize("path", ["", "network.html", "maze.html", "diffusion.html", "gan.html"])
def test_a_browser_without_3d_pictures_says_so(browser, address, path):
    page = browser.new_page()
    page.add_init_script(
        SEEN
        + """const real = HTMLCanvasElement.prototype.getContext;
        HTMLCanvasElement.prototype.getContext = function (kind, ...more) {
            return kind.includes("webgl") ? null : real.call(this, kind, ...more);
        };"""
    )
    page.goto(alone(f"{address}{path}"))
    expect(page.locator("#message")).to_contain_text("3D is not available")
    page.close()


def test_a_plan_for_the_learning_rate_and_its_steps(page):
    walker = page.locator(".walker").first
    expect(walker.get_by_label("Length of the schedule in steps")).to_have_count(0)
    # An answer to the settings before this one may still be on its way.
    with page.expect_response(
        lambda answer: "cosine" in (answer.request.post_data or "")
    ) as answer:
        walker.get_by_label("Learning rate schedule").select_option("cosine")
    ready(page)
    run = answer.value.json()
    assert run["rate"][0] > run["rate"][150] > run["rate"][-1]
    expect(walker.get_by_label("Length of the schedule in steps")).to_have_count(1)
    page.click("#tab-sizes")
    expect(page.locator("#lengths path").first).to_be_visible()
    expect(page.locator("#rate-plan path").first).to_be_visible()
    page.reload()
    ready(page)
    expect(walker.get_by_label("Learning rate schedule")).to_have_value("cosine")


def test_a_swarm_of_birds_is_drawn_at_its_real_places(page):
    with page.expect_response(
        lambda answer: "ParticleSwarm" in (answer.request.post_data or "")
    ) as answer:
        page.locator(".walker select").first.select_option("ParticleSwarm")
    ready(page)
    company = answer.value.json()["company"]
    assert (company["shape"], company["count"]) == ("points", 12)
    drawn = page.evaluate(
        """async (company) => {
            const here = (file) => import(new URL(file, location.href).href);
            const { Company } = await here("js/surface/company.js"), THREE = await import("three");
            const birds = new Company({ company }, new THREE.Color("white"), 1);
            const matrix = new THREE.Matrix4();
            const lay = (step) => birds.lay(step, (a, b) => [a, b], (u, v) => u + v, 0.5);
            lay(0);
            const before = birds.group.visible;
            lay(3);
            birds.balls.getMatrixAt(2, matrix);
            return { before, now: birds.group.visible, at: matrix.elements.slice(12, 15) };
        }""",
        company,
    )
    w0, w1 = np.frombuffer(b64decode(company["places"]), "<f4").reshape(-1, 12, 2)[3, 2]
    assert (drawn["before"], drawn["now"]) == (False, True)
    assert drawn["at"] == pytest.approx([w0, w0 + w1 + 0.5, -w1], rel=1e-5)
