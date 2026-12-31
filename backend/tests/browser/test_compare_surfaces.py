"""The page that shows several cost surfaces side by side."""

import json
import math
import re
from urllib.parse import quote, unquote

import pytest
from playwright.sync_api import expect
from test_film import LISTEN, saved
from test_page import SEEN, address, alone, browser  # noqa: F401

EXAMPLES = [
    "With and without an L2 penalty",
    "Two learning rates",
    "Activation functions of one neuron",
    "Squared and robust loss",
    "Four optimizers on Rosenbrock",
    "Batch size 10 and 200",
]


@pytest.fixture
def page(browser, address):  # noqa: F811
    page = browser.new_page(viewport={"width": 1440, "height": 900}, reduced_motion="reduce")
    page.add_init_script(SEEN)
    problems = []
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.goto(alone(f"{address}compare-surfaces.html"))
    settled(page)
    yield page
    page.close()
    assert not problems


def settled(page):
    """Waits for the numbers and goes to the last step."""
    page.wait_for_function(
        "!document.body.hasAttribute('aria-busy') && document.querySelector('#results tbody tr')"
    )
    go_to(page, "t.max")


def go_to(page, step):
    page.evaluate(
        "() => { const t = document.querySelector('#time'); t.step = 1;"
        f"t.value = {step}; t.dispatchEvent(new Event('input')); }}"
    )


def open_example(page, name):
    before = page.url
    page.get_by_label("Examples").select_option(label=name)
    if name != EXAMPLES[0]:
        page.wait_for_function("(old) => location.href !== old", arg=before)
    settled(page)


def plan_of(page):
    return json.loads(unquote(page.url.split("#")[1]))


def calculated(page, address, plan):  # noqa: F811
    """The same surfaces and walks, asked for once more and without the page."""

    def post(path, data):
        return page.request.post(address + path, data=data).json()

    data = post("generate_data", plan["data"])["id"]
    found = []
    for pane in plan["panes"]:
        asked = {"model": plan["model"], "settings": pane["settings"]}
        names = {"model": post("configure_model", asked)["name"], "data_id": data}
        walk = {"algorithm": pane["algorithm"], "hyperparameters": pane["walk"]}
        run = post(
            "run_simulation", names | walk | {"start": plan["start"], "max_steps": plan["steps"]}
        )
        facts = page.request.get(address + "analyze", params=names).json()
        grid = page.request.get(address + "cost_grid", params=names | {"resolution": 110}).json()
        found.append({"run": run, "facts": facts, "grid": grid})
    return found


def table(page):
    rows = page.locator("#results tr").all()
    heads, *body = [row.locator("th, td").all_inner_texts() for row in rows]
    return [dict(zip(heads, row, strict=True)) for row in body]


def number(text):
    """Reads what `short` in format.js has written."""
    small = str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "-0123456789")
    found = re.fullmatch(r"(?:([−\d.]+)×)?10([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)", text)
    if found:
        front = float((found[1] or "1").replace("−", "-"))
        return front * 10 ** int(found[2].translate(small))
    return float(text.replace("−", "-"))


@pytest.mark.parametrize("example", EXAMPLES)
def test_the_table_holds_the_numbers_of_the_backend(page, address, example):  # noqa: F811
    open_example(page, example)
    expect(page.locator("#message")).to_be_empty()
    found = calculated(page, address, plan_of(page))
    rows = table(page)
    assert len(rows) == len(found) == page.locator(".pane:not([hidden])").count()
    for row, one in zip(rows, found, strict=True):
        run, places = one["run"], one["facts"]["minimum"]["places"]
        assert number(row["Final cost"]) == pytest.approx(run["cost"][-1], rel=1e-2)
        assert int(row["Steps"]) == run["steps"]
        end = run["w0"][-1], run["w1"][-1]
        away = min(math.dist(end, place) for place in places)
        assert number(row["Distance to minimum"]) == pytest.approx(away, rel=1e-2)


def test_the_examples_say_what_happens(page, address):  # noqa: F811
    runs = {}
    for example in EXAMPLES:
        open_example(page, example)
        runs[example] = calculated(page, address, plan_of(page))

    plain, bowl = runs["With and without an L2 penalty"]
    assert bowl["run"]["steps"] < plain["run"]["steps"]
    lowest = [math.hypot(*one["facts"]["minimum"]["places"][0]) for one in (plain, bowl)]
    assert lowest[1] < lowest[0]

    slow, wild = (one["run"] for one in runs["Two learning rates"])
    assert slow["cost"] == pytest.approx(wild["cost"], rel=1e-9)
    middle = runs["Two learning rates"][0]["facts"]["minimum"]["w"]
    for k in range(8):
        for w, center in zip(("w0", "w1"), middle, strict=True):
            now, then = (run[w][k] - center for run in (slow, slow))
            after = slow[w][k + 1] - center, wild[w][k + 1] - center
            assert after[0] == pytest.approx(0.9 * now, rel=1e-6)
            assert abs(after[1]) == pytest.approx(0.9 * abs(then), rel=1e-6)
            assert (wild[w][k] - center) * after[1] < 0, "every step crosses the valley"

    lows = [one["facts"]["minimum"]["cost"] for one in runs["Activation functions of one neuron"]]
    assert max(lows) > 3 * min(lows)

    squared, robust = runs["Squared and robust loss"]
    highest = [max(map(max, one["grid"]["cost"])) for one in (squared, robust)]
    assert highest[0] > 2 * highest[1]

    down, momentum, adam, newton = (one["run"] for one in runs["Four optimizers on Rosenbrock"])
    assert down["stopped"] == adam["stopped"] == "step_limit"
    assert momentum["stopped"] == newton["stopped"] == "minimum"
    assert newton["steps"] < 10 and 100 < momentum["steps"] < 1000

    few, whole = (one["run"] for one in runs["Batch size 10 and 200"])
    after_two = few["excess_cost"][few["epoch"].index(2)]
    assert whole["excess_cost"][36] > after_two > whole["excess_cost"][46]
    assert few["stopped"] == "step_limit" and whole["stopped"] == "minimum"


def test_one_scale_covers_all_surfaces_and_own_scales_say_so(page, address):  # noqa: F811
    found = calculated(page, address, plan_of(page))
    tops = [max(map(max, one["grid"]["cost"])) for one in found]
    expect(page.locator("#scale")).to_have_text(f"Shared scale: cost 0.036 to {max(tops):.3g}")
    # The cost axis of both surfaces goes up to the same number, which only B reaches.
    ends = [
        page.locator(".pane").nth(i).locator(".labels span").get_by_text("30", exact=True)
        for i in (0, 1)
    ]
    for end in ends:
        expect(end).to_have_count(1)
    page.locator("label", has_text="Separate scales").click()
    expect(page.locator("#scale")).to_contain_text("cannot be compared")
    for i, top in enumerate(tops, 1):
        expect(page.locator(f".pane:nth-of-type({i}) .heights")).to_contain_text(f"to {top:.3g}")
    expect(ends[0]).to_have_count(0)
    expect(ends[1]).to_have_count(1)
    assert plan_of(page)["range"] == "own"


def test_all_surfaces_turn_and_play_together(page):
    # Where the name of w0 stands in a pane, in whole pixels.
    axis = """(i) => document.querySelectorAll('.pane')[i].querySelector('.axis')
        .style.transform.match(/[-\\d.]+/g).slice(0, 2).map(Math.round).join()"""
    before = page.evaluate(axis, 0)
    box = page.locator(".pane").nth(1).bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 90, y + 20, steps=4)
    page.mouse.up()
    page.wait_for_function(f"(old) => ({axis})(0) !== old", arg=before)
    page.wait_for_function(f"({axis})(0) === ({axis})(1)")
    page.keyboard.press("0")
    page.wait_for_function(f"(old) => ({axis})(0) === old", arg=before)
    go_to(page, 10)
    expect(page.locator("#now")).to_have_text("10 of 148")
    page.keyboard.press("ArrowRight")
    expect(page.locator("#now")).to_have_text("11 of 148")
    page.locator("label", has_text="Map").click()
    for pane in (0, 1):
        expect(page.locator(".pane").nth(pane).locator(".axis")).to_have_count(2)


def test_a_change_belongs_to_one_surface_and_the_address_keeps_it(page):
    first = table(page)
    page.locator("#tabs label").nth(1).click()
    field = page.get_by_label("Penalty λ (L2)", exact=True)
    expect(field).to_have_value("1")
    field.fill("3")
    field.press("Enter")
    expect(page.locator(".pane .head").nth(1)).to_contain_text("Penalty λ (L2) 3")
    settled(page)
    rows = table(page)
    assert rows[0] == first[0] and rows[1]["Final cost"] != first[1]["Final cost"]
    # The same field once more: its slider still belongs to the settings in use.
    field.fill("5")
    field.press("Enter")
    expect(page.locator(".pane .head").nth(1)).to_contain_text("Penalty λ (L2) 5")
    page.get_by_role("button", name="Add").click()
    expect(page.locator(".pane:not([hidden])")).to_have_count(3)
    page.get_by_label("Algorithm", exact=True).select_option(label="Newton's method")
    expect(page.locator(".pane .head").nth(2)).to_contain_text("Newton's method")
    settled(page)
    rows = table(page)
    page.reload()
    settled(page)
    assert table(page) == rows
    page.get_by_role("button", name="Remove this surface").click()
    expect(page.locator(".pane:not([hidden])")).to_have_count(2)


def test_other_models_and_strange_addresses_work(browser, address, page):  # noqa: F811
    for model in ("logistic_regression", "network", "himmelblau", "curve_regression"):
        if model == "logistic_regression":
            page.locator("#pattern").select_option("classes")
        else:
            if model == "network":
                page.locator("#pattern").select_option("wave")
            page.locator("#model").select_option(model)
        page.wait_for_function(f"decodeURIComponent(location.hash).includes('{model}')")
        settled(page)
        expect(page.locator("#message")).to_be_empty()
        assert len(table(page)) == 2
    for text in (
        "nonsense",
        json.dumps({"panes": [{"algorithm": "x"}, 3], "model": 7, "start": ["a"]}),
    ):
        other = browser.new_page()
        other.goto(alone(f"{address}compare-surfaces.html#{quote(text)}"))
        settled(other)
        assert len(table(other)) == 2
        other.close()


def test_all_surfaces_are_filmed_together(page):
    page.select_option("#speed", "120")
    button = page.locator("#film")
    page.evaluate(LISTEN)
    _, video = saved(page, button.click)
    panes = page.locator("#panes").bounding_box()
    # The strips above and below the surfaces hold the words of the film.
    assert video["size"] == pytest.approx([panes["width"], panes["height"] + 94], abs=2)
    assert video["seconds"] > 0.6
    assert page.evaluate("written.at(-1)") == "Step 148 of 148"
    first, last = video["pictures"]
    assert first["colors"] > 500 and last["colors"] > 500
    changed = first["image"] != last["image"]
    assert changed
    expect(button).to_have_text("Save video")
    expect(page.locator("#now")).to_have_text("148 of 148")


def test_a_phone_shows_all_surfaces_at_once(browser, address):  # noqa: F811
    page = browser.new_page(viewport={"width": 390, "height": 760}, has_touch=True, is_mobile=True)
    page.add_init_script(SEEN)
    page.goto(alone(f"{address}compare-surfaces.html"))
    for example in ("0", "4"):
        page.select_option("#example", example)
        settled(page)
        assert page.evaluate("[document.documentElement.scrollWidth, innerWidth]") == [390, 390]
        panes = [pane.bounding_box() for pane in page.locator(".pane:not([hidden])").all()]
        assert len(panes) == (2 if example == "0" else 4)
        assert panes[-1]["y"] + panes[-1]["height"] - panes[0]["y"] < 760
        assert all(pane["width"] > 170 and pane["height"] > 200 for pane in panes)
    page.close()
