"""The page that finds groups."""

import json
from urllib.parse import unquote

import pytest
from playwright.sync_api import expect
from test_film import saved
from test_page import SEEN, address, alone, browser, stop  # noqa: F401


@pytest.fixture
def page(browser, address):  # noqa: F811
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    page.add_init_script(SEEN)
    problems = []
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.goto(alone(f"{address}clusters.html"))
    found(page)
    yield page
    page.close()
    assert not problems


def found(page):
    """Waits for the numbers, stops the playback and goes to the last step."""
    page.wait_for_function(
        "!document.body.hasAttribute('aria-busy') && document.querySelector('#scores strong')"
    )
    stop(page)
    to_step(page, "t.max")


def to_step(page, step):
    page.evaluate(
        "() => { const t = document.querySelector('#time'); t.step = 1;"
        f"t.value = {step}; t.dispatchEvent(new Event('input')); }}"
    )


def plan(page):
    return json.loads(unquote(page.url.split("#")[1]))


def answer(page, address, path="find_groups"):  # noqa: F811
    return page.request.post(f"{address}{path}", data=plan(page)).json()


def score(page):
    return float(page.locator("#scores strong").first.inner_text().replace("−", "-"))


def fact(page, name):
    return page.locator(f"#about dt:text-is('{name}') + dd").inner_text()


def on_screen(page, place, reach):
    """Where a place of the plane is on the screen. The drawing leaves the same edges free."""
    box = page.locator("#plane").bounding_box()
    below = page.locator("#player").bounding_box()["height"] + 30
    unit = min(box["width"] - 36, box["height"] - 60 - below) / 2 / reach
    x = box["x"] + box["width"] / 2 + place[0] * unit
    return x, box["y"] + 60 + (box["height"] - 60 - below) / 2 - place[1] * unit


def example(page, name):
    before = page.url
    page.get_by_label("Examples").select_option(label=name)
    page.wait_for_function("(old) => location.href !== old", arg=before)
    found(page)


def test_every_step_shows_the_numbers_of_the_backend(page, address):  # noqa: F811
    for method in ("k-means", "Gaussian mixture"):
        page.locator("#methods label", has_text=method).click()
        page.wait_for_function(
            f"decodeURIComponent(location.hash).includes("
            f"'{'means' if method == 'k-means' else 'mixture'}')"
        )
        found(page)
        result = answer(page, address)
        frames = result["frames"]
        for k in (0, 1, len(frames) - 1):
            to_step(page, k)
            expect(page.locator("#now")).to_have_text(f"Step {k} of {len(frames) - 1}")
            assert score(page) == pytest.approx(frames[k]["score"], rel=1e-4)
            shares = [float(s.split()[0]) for s in page.locator("#groups .share").all_inner_texts()]
            assert shares == pytest.approx([100 * s for s in frames[k]["shares"]], abs=0.051)
        ending = "Converged" if result["settled"] else "Stopped at the maximum number of steps"
        expect(page.locator("#say")).to_contain_text(ending)


def test_dbscan_goes_from_point_to_point(page, address):  # noqa: F811
    example(page, "Two moons, DBSCAN")
    result = answer(page, address)
    assert page.locator("#scores strong").first.inner_text() == "2"
    alone = sum(1 for e in result["events"] if e[3] == "stray")
    to_step(page, 1)
    expect(page.locator("#say")).to_contain_text("starts cluster 1")
    page.locator("#say").click()
    page.keyboard.press("ArrowRight")
    expect(page.locator("#now")).to_contain_text("Step 2 of")
    expect(page.locator("#say")).to_contain_text(
        f"Point {result['events'][1][0] + 1} is within the radius"
    )
    to_step(page, "t.max")
    assert int(fact(page, "Noise points")) <= alone
    expect(page.locator("#tab-starts")).to_be_hidden()
    page.get_by_role("tab", name="Choosing the radius").click()
    expect(page.locator("#near-text")).to_contain_text(
        f"The {fact(page, 'Core points')} points below"
    )


def test_clicking_adds_a_point_and_takes_it_away_again(page, address):  # noqa: F811
    to = on_screen(page, (1.5, -1.5), answer(page, address)["reach"])
    page.mouse.click(*to)
    expect(page.locator("#clear")).to_have_text("Remove my point")
    found(page)
    assert plan(page)["added"][0] == pytest.approx([1.5, -1.5], abs=0.02)
    assert fact(page, "Points") == "301"
    page.mouse.move(to[0] + 1, to[1])
    expect(page.locator("#tip")).to_contain_text("Point 301")
    page.reload()
    found(page)
    assert fact(page, "Points") == "301"
    page.mouse.click(*to)
    expect(page.locator("#clear")).to_be_hidden()
    found(page)
    assert fact(page, "Points") == "300"


def test_a_centre_can_be_dragged_to_another_start(page, address):  # noqa: F811
    to_step(page, 0)
    result = answer(page, address)
    centre, reach = result["frames"][0]["centres"][2], result["reach"]
    page.mouse.move(*on_screen(page, centre, reach))
    page.mouse.down()
    page.mouse.move(*on_screen(page, (0.5, 0.5), reach), steps=4)
    page.mouse.move(*on_screen(page, (-1.5, 1.5), reach), steps=4)
    page.mouse.up()
    page.wait_for_function('decodeURIComponent(location.hash).includes(\'"start":"own"\')')
    found(page)
    expect(page.get_by_label("Initialization")).to_have_value("own")
    kept = plan(page)
    assert kept["centres"][2] == pytest.approx([-1.5, 1.5], abs=0.02)
    assert kept["centres"][0] == pytest.approx(result["frames"][0]["centres"][0], abs=0.001)
    assert score(page) == pytest.approx(answer(page, address)["frames"][-1]["score"], rel=1e-4)
    page.locator("label", has_text="Move centroids").click()
    page.mouse.click(*on_screen(page, (1.7, 1.7), reach))
    page.wait_for_function("decodeURIComponent(location.hash).includes('1.7')")
    found(page)


def test_only_own_points(page):
    page.get_by_label("Shape", exact=True).select_option("own")
    expect(page.locator("#say")).to_contain_text("5 more are needed")
    for x, y in ((500, 200), (520, 220), (800, 400), (700, 200), (700, 450)):
        page.mouse.click(x, y)
    page.wait_for_function("document.querySelector('#say').textContent.includes('Converged')")
    found(page)
    assert fact(page, "Points") == "5" and score(page) == 0
    # The same with the keys: the cross begins in the middle.
    page.locator("#plane").focus()
    page.keyboard.press("ArrowUp")
    page.keyboard.press("Enter")
    page.wait_for_function("document.querySelector('#clear').textContent.includes('6')")
    found(page)
    assert plan(page)["added"][-1] == [0, 0.05]


def test_many_starts_and_the_way_to_each_of_them(page, address):  # noqa: F811
    example(page, "A local minimum of k-means")
    results = page.locator("#results button")
    expect(results.first).to_contain_text("Best", timeout=20000)
    tried = answer(page, address, "try_group_starts")
    stuck = round(100 * tried["starts"]["random"]["stuck"])
    expect(page.locator("#starts-text")).to_contain_text(f"{stuck} of 100 starts with random")
    assert stuck > 50 and score(page) > 2 * tried["best"]
    results.first.click()
    page.wait_for_function(
        "(best) => Math.abs(parseFloat(document.querySelector('#about') && "
        "document.querySelector('#results [aria-pressed=true] small')?.textContent) - best) < 1e-3",
        arg=tried["best"],
    )
    found(page)
    assert score(page) == pytest.approx(tried["best"], rel=1e-4)
    assert page.locator("#scores strong").nth(1).inner_text() == "1.000"


def test_the_number_of_groups_can_be_picked_from_the_scores(page):
    example(page, "Choosing k with the elbow")
    expect(page.locator("#counts-text")).to_contain_text("best with 4", timeout=30000)
    page.locator("#by-bic circle[r='12']").nth(3).click()
    expect(page.get_by_label("Number of clusters k", exact=True)).to_have_value("4")
    found(page)
    expect(page.locator("#groups .group")).to_have_count(4)
    assert page.locator("#scores strong").nth(1).inner_text() == "1.000"


@pytest.mark.parametrize(
    ("name", "low", "high"),
    [
        ("A local minimum of k-means", 0.5, 0.85),
        ("Elongated clusters, k-means", 0, 0.6),
        ("Elongated clusters, Gaussian mixture", 0.98, 1),
        ("Two moons, k-means", 0, 0.8),
        ("Two moons, DBSCAN", 1, 1),
        ("Soft assignment", 0.7, 0.95),
        ("Clusters of different density", 0, 0.8),
    ],
)
def test_the_examples_show_what_they_say(page, name, low, high):
    example(page, name)
    assert low <= float(page.locator("#scores strong").nth(1).inner_text()) <= high
    page.locator("label", has_text="Surface").click()
    expect(page.locator("#scale")).to_contain_text("Height:")
    found(page)
    expect(page.locator("#labels")).to_contain_text("1")
    expect(page.locator("#message")).to_be_empty()
    page.reload()
    found(page)
    expect(page.locator("#space")).to_be_visible()


@pytest.mark.parametrize("view", ["Plane", "Surface"])
def test_every_view_can_be_filmed(page, view):
    example(page, "Elongated clusters, Gaussian mixture")
    page.locator("#view label", has_text=view).click()
    found(page)
    page.select_option("#speed", "3")
    _, video = saved(page, page.locator("#film").click)
    stage = page.locator("#stage").bounding_box()
    assert video["size"] == pytest.approx([stage["width"], stage["height"]], abs=2)
    first, last = video["pictures"]
    assert first["colors"] > 200 and last["colors"] > 200
    changed = first["image"] != last["image"]
    assert changed


def test_without_3d_pictures_the_plane_still_works(browser, address):  # noqa: F811
    page = browser.new_page()
    page.add_init_script(
        SEEN
        + """const real = HTMLCanvasElement.prototype.getContext;
        HTMLCanvasElement.prototype.getContext = function (kind, ...more) {
            return kind.includes("webgl") ? null : real.call(this, kind, ...more);
        };"""
    )
    page.goto(alone(f"{address}clusters.html"))
    found(page)
    expect(page.locator("#message")).to_be_empty()
    page.locator("#view label", has_text="Surface").click()
    expect(page.locator("#message")).to_contain_text("3D is not available")
    page.locator("#view label", has_text="Plane").click()
    found(page)
    expect(page.locator("#message")).to_be_empty()
    page.close()


def test_small_screens_do_not_scroll_sideways(browser, address):  # noqa: F811
    page = browser.new_page(viewport={"width": 390, "height": 800})
    page.add_init_script(SEEN)
    page.goto(alone(f"{address}clusters.html"))
    found(page)
    for tab in ("Many starts", "Choosing k"):
        page.get_by_role("tab", name=tab).click()
        assert page.evaluate("document.documentElement.scrollWidth") <= 390
    assert page.locator("#plane").bounding_box()["height"] > 250
    page.close()
