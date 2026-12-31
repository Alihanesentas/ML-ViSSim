"""The page that draws borders between two classes."""

import json
from urllib.parse import quote, unquote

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
    page.goto(alone(f"{address}borders.html"))
    learned(page)
    yield page
    page.close()
    assert not problems


def learned(page):
    """Waits for the numbers, stops the playback and goes to the last step."""
    page.wait_for_function(
        "!document.body.hasAttribute('aria-busy') && document.querySelector('#scores strong')"
    )
    stop(page)
    to_frame(page, "t.max")


def to_frame(page, frame):
    page.evaluate(
        "() => { const t = document.querySelector('#time'); t.step = 1;"
        f"t.value = {frame}; t.dispatchEvent(new Event('input')); }}"
    )


def plan(page):
    return json.loads(unquote(page.url.split("#")[1]))


def answer(page, address, **other):  # noqa: F811
    return page.request.post(f"{address}learn_border", data=plan(page) | other).json()


def marks_of(page):
    return [float(s.split()[0]) for s in page.locator("#scores strong").all_inner_texts()]


def fact(page, name):
    return page.locator(f"#about dt:text-is('{name}') + dd").inner_text()


def open_plan(page, **settings):
    page.evaluate("(to) => history.replaceState(null, '', to)", f"#{quote(json.dumps(settings))}")
    page.reload()
    learned(page)


def example(page, name):
    before = page.url
    page.get_by_label("Examples").select_option(label=name)
    page.wait_for_function("(old) => location.href !== old", arg=before)
    learned(page)


def on_screen(page, place, reach):
    """Where a place of the plane is on the screen. The drawing leaves the same edges free."""
    box = page.locator("#plane").bounding_box()
    below = page.locator("#player").bounding_box()["height"] + 30
    unit = min(box["width"] - 36, box["height"] - 60 - below) / 2 / reach
    x = box["x"] + box["width"] / 2 + place[0] * unit
    return x, box["y"] + 60 + (box["height"] - 60 - below) / 2 - place[1] * unit


METHODS = ["perceptron", "street", "naive", "linear", "square"]
METHODS += ["nearest", "tree", "forest", "ada", "gradient"]


@pytest.mark.parametrize("method", METHODS)
def test_every_method_shows_the_numbers_of_the_backend(page, address, method):  # noqa: F811
    open_plan(page, method=method, rows=80, trees=15, wrong=0.05)
    result = answer(page, address)
    for k in (0, len(result["frames"]) // 2, len(result["frames"]) - 1):
        to_frame(page, k)
        frame = result["frames"][k]
        expect(page.locator("#now")).to_have_text(f"Step {frame['step']} of {result['steps']}")
        right = [100 * frame["test"], 100 * frame["train"]]
        assert marks_of(page) == pytest.approx(right, abs=0.051)
        assert "undefined" not in page.locator("#facts").inner_text()
        assert "NaN" not in page.locator("#facts").inner_text()
    assert fact(page, "Training points") == "56"


def test_the_colour_of_a_place_is_the_answer_there(page, address):  # noqa: F811
    result = answer(page, address)
    pixels = """([x, y]) => {
        const c = document.querySelector('#plane'), s = c.width / c.clientWidth;
        const b = c.getBoundingClientRect(), pen = c.getContext('2d');
        return [...pen.getImageData((x - b.left) * s, (y - b.top) * s, 1, 1).data]; }"""
    for place, blue in (((-1, 1.05), False), ((0.6, -1.3), True)):
        at = on_screen(page, place, result["reach"])
        red, _, other, _ = page.evaluate(pixels, at)
        assert (other > red) == blue
        page.mouse.move(*at)
        expect(page.locator("#tip")).to_contain_text(f"Prediction: {'blue' if blue else 'orange'}")


def test_a_click_adds_a_point_of_the_chosen_class(page, address):  # noqa: F811
    to = on_screen(page, (1.5, 1.5), answer(page, address)["reach"])
    page.locator("#clicks label", has_text="Add blue").click()
    page.mouse.click(*to)
    expect(page.locator("#clear")).to_have_text("Remove my point")
    learned(page)
    assert plan(page)["added"][0] == pytest.approx([1.5, 1.5, 1], abs=0.02)
    assert fact(page, "Training points") == "141"
    page.reload()
    learned(page)
    page.mouse.move(to[0] + 1, to[1])
    expect(page.locator("#tip")).to_contain_text("True class: blue")
    page.mouse.click(*to)
    expect(page.locator("#clear")).to_be_hidden()
    learned(page)
    assert fact(page, "Training points") == "140"


def test_only_own_points_and_the_keyboard(page):
    page.get_by_label("Shape").select_option("own")
    expect(page.locator("#say")).to_contain_text("Each class needs some")
    page.locator("#plane").focus()
    page.keyboard.press("ArrowRight")
    page.keyboard.press("Enter")
    expect(page.locator("#clear")).to_have_text("Remove my point")
    page.locator("#clicks label", has_text="Add blue").click()
    page.locator("#plane").focus()
    for _ in range(12):
        page.keyboard.press("ArrowUp")
    page.keyboard.press("Enter")
    expect(page.locator("#clear")).to_have_text("Remove my 2 points")
    learned(page)
    expect(page.locator("#scores strong").nth(1)).to_have_text("100.0 %")
    expect(page.locator("#scores strong").first).to_have_text("–")
    expect(page.locator("#message")).to_be_empty()


def test_all_ten_next_to_each_other(page, address):  # noqa: F811
    page.get_by_role("tab", name="All ten").click()
    expect(page.locator("#all-text")).to_contain_text("Highest test accuracy")
    cards = page.locator("#ends button")
    expect(cards).to_have_count(10)
    shown = cards.locator("small").all_inner_texts()
    for name, text in zip(METHODS, shown, strict=True):
        right = answer(page, address, method=name)["frames"][-1]["test"]
        assert text == f"{100 * right:.1f} % test accuracy"
    cards.nth(6).click()
    page.wait_for_function('decodeURIComponent(location.hash).includes(\'"method":"tree"\')')
    learned(page)
    expect(cards.nth(6)).to_have_attribute("aria-pressed", "true")
    expect(cards).to_have_count(10)


def test_one_setting_over_all_its_values(page):
    open_plan(page, method="nearest", wrong=0.12, noise=0.15, tab="setting")
    expect(page.locator("#setting-text")).to_contain_text("highest test accuracy at")
    page.locator("#setting circle[r='12']").last.click()
    expect(page.get_by_label("Neighbours k", exact=True)).to_have_value("100")
    page.locator("#method").select_option("naive")
    expect(page.locator("#tab-setting")).to_be_hidden()
    expect(page.locator("#panel-progress")).to_be_visible()


def test_a_perceptron_never_settles_on_a_ring(page):
    example(page, "Perceptron on non-separable data")
    expect(page.locator("#say")).to_contain_text("without converging")
    example(page, "The same data with an RBF kernel")
    assert min(marks_of(page)) >= 95
    assert int(fact(page, "Support vectors")) < int(fact(page, "Training points")) / 2


def test_one_neighbour_learns_by_heart(page):
    example(page, "Overfitting with k = 1")
    test, train = marks_of(page)
    assert train == 100 and test < 85
    expect(page.locator("#setting-text")).to_contain_text("highest test accuracy at")
    best = page.locator("#setting-text").inner_text().split("with ")[1].split()[0]
    assert float(best) > test + 5


def test_a_deep_tree_and_the_forest(page, address):  # noqa: F811
    example(page, "A decision tree without a depth limit")
    tree, train = marks_of(page)
    marks = [frame["test"] for frame in answer(page, address)["frames"]]
    assert train == 100
    assert 100 * max(marks[:8]) >= tree
    example(page, "The same data, random forest")
    assert marks_of(page)[0] > tree


def test_boosting_and_the_naive_method(page):
    example(page, "AdaBoost with decision stumps")
    assert min(marks_of(page)) > 90
    to_frame(page, 0)
    assert max(marks_of(page)) < 90
    example(page, "Naive Bayes on XOR")
    assert marks_of(page)[0] < 65
    page.locator("#method").select_option("square")
    page.wait_for_function("decodeURIComponent(location.hash).includes('square\"')")
    learned(page)
    assert marks_of(page)[0] > 90


def test_simple_shapes_fail_on_spirals(page):
    example(page, "All ten on two spirals")
    expect(page.locator("#all-text")).to_contain_text("Highest test accuracy", timeout=20_000)
    marks = [float(t.split()[0]) for t in page.locator("#ends small").all_inner_texts()]
    simple = [marks[METHODS.index(name)] for name in ("perceptron", "naive", "linear", "square")]
    assert max(simple) < 75
    assert marks[METHODS.index("nearest")] > 90


def test_the_steps_are_saved_as_a_video(page):
    page.select_option("#speed", "3")
    _, video = saved(page, page.locator("#film").click)
    assert video["seconds"] > 1
    expect(page.locator("#time")).to_have_value(page.locator("#time").get_attribute("max"))


def test_a_phone_shows_it_without_scrolling_sideways(browser, address):  # noqa: F811
    page = browser.new_page(viewport={"width": 390, "height": 844}, has_touch=True, is_mobile=True)
    page.add_init_script(SEEN)
    page.goto(alone(f"{address}borders.html"))
    learned(page)
    for tab in ("All ten", "One setting", "Every step"):
        page.get_by_role("tab", name=tab).tap()
        assert page.evaluate("document.documentElement.scrollWidth") == 390
    page.close()
