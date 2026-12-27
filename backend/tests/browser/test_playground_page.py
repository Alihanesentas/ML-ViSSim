"""The page for models of one's own, in a real browser."""

import re

import pytest
from playwright.sync_api import expect
from test_page import address, browser, opened  # noqa: F401

READY = "!document.body.hasAttribute('aria-busy') && document.querySelector('#numbers .run')"
TABLE = "size,rooms,age,price\n" + "\n".join(
    f"{40 + 7 * k % 90},{1 + k % 4},{k * 13 % 50},{100 + 3 * (40 + 7 * k % 90) - k * 13 % 50}"
    for k in range(60)
)


@pytest.fixture
def page(browser, address):  # noqa: F811
    with opened(browser, f"{address}playground.html", reduced_motion="reduce") as page:
        yield page


def settle(page):
    page.wait_for_timeout(150)
    page.wait_for_function(READY)


def write(page, formula):
    page.locator("#formula").fill(formula)
    page.locator("#formula").press("Enter")
    settle(page)


def weights(page):
    return page.locator("#weights .weight > span").all_inner_texts()


def test_a_formula_makes_its_own_weights(page):
    write(page, "slope * x1 + bend * x2^2 + shift")
    assert sorted(weights(page)) == ["bend", "shift", "slope"]
    expect(page.locator("#read")).to_contain_text("3 weights")
    assert set(page.locator("#axis0 option").all_inner_texts()) == {"slope", "bend", "shift"}
    # The numbers written into the model are those of the last step.
    page.click("#tab-values")
    assert page.locator("#values tbody tr").count() == 3
    assert "shift" not in page.locator("#written").inner_text()


def test_what_cannot_be_read_is_explained_and_the_page_goes_on(page):
    page.locator("#formula").fill("w0 + w1 * x9")
    page.locator("#formula").press("Enter")
    expect(page.locator("#problem")).to_contain_text("no column x9")
    write(page, "w0 + w1 * x1")
    expect(page.locator("#problem")).to_have_text("")
    assert weights(page) == ["w0", "w1"]


def test_the_curve_is_what_the_model_predicts(page):
    """The page calculates the predictions itself. They have to be those of the backend."""
    with page.expect_response("**/run_playground") as answer:
        page.select_option("#example", "2")
    settle(page)
    seen = answer.value.json()
    assert len(seen["learned"]) == 10
    cost = page.evaluate(
        """async (answer) => {
            const { built } = await import("./js/core/formula.js");
            const { floats } = await import("./js/core/page.js");
            const run = answer.runs[0], path = floats(run.path), n = answer.learned.length;
            const last = path.slice(-n);
            const w = Object.fromEntries(answer.learned.map((name, i) => [name, last[i]]));
            const predict = built(answer.reading.tree), { columns, y } = answer.seen;
            const costs = y.map((y, i) => (predict({ ...w, x: columns.x[i] }) - y) ** 2 / 2);
            return costs.reduce((sum, cost) => sum + cost, 0) / costs.length;
        }""",
        seen,
    )
    assert cost == pytest.approx(seen["runs"][0]["cost"][-1], rel=1e-5)
    expect(page.locator("#guess-plot path").first).to_be_visible()


@pytest.mark.parametrize("example", range(7))
def test_every_example_works(page, example):
    page.select_option("#example", str(example))
    settle(page)
    assert page.locator("#message").inner_text() == ""
    assert page.locator("#example-text").inner_text()
    assert "Ran away" not in page.locator("#numbers").inner_text()


def test_a_table_brings_its_columns(page):
    page.locator("[name=source][value=table]").evaluate("radio => radio.click()")
    file = {"name": "homes.csv", "mimeType": "text/csv", "buffer": TABLE.encode()}
    page.set_input_files("#file", file)
    expect(page.locator("#file-note")).to_contain_text("60 complete rows, 4 columns")
    settle(page)
    assert page.locator("#columns button").all_inner_texts() == ["size", "rooms", "age"]
    assert weights(page) == ["w0", "w1", "w2", "w3"]
    page.select_option("#target", "size")
    settle(page)
    assert page.locator("#columns button").all_inner_texts() == ["rooms", "age", "price"]
    # A table is private: it is not written into the address.
    assert "#" not in page.url


def test_another_cut_shows_the_place_of_that_step(page):
    page.select_option("#axis0", "w3")
    settle(page)
    page.locator("#time").evaluate("t => { t.value = 3; t.dispatchEvent(new Event('input')); }")
    page.click("#cut")
    settle(page)
    expect(page.locator("#about-cut")).to_contain_text("where Adam stood")
    expect(page.locator("#now")).to_contain_text("Step 3 of")


def test_a_weight_can_be_kept_and_a_link_brings_everything_back(page):
    page.get_by_label("w0 at the start").fill("0.75")
    page.get_by_label("Learn w0").uncheck()
    settle(page)
    page.click("#tab-values")
    expect(page.locator("#values .still")).to_contain_text("0.75")
    page.wait_for_function("location.hash.includes('0.75')")
    page.reload()
    settle(page)
    expect(page.get_by_label("Learn w0")).not_to_be_checked()
    assert page.get_by_label("w0 at the start").input_value() == "0.75"


def test_algorithms_can_be_added_changed_and_removed(page):
    page.click("#add")
    settle(page)
    assert page.locator("#numbers .run").count() == 3
    page.locator("#walkers select[aria-label=Algorithm]").first.select_option("OwnRule")
    settle(page)
    assert re.search("own", page.locator("#numbers .run").first.inner_text(), re.I)
    page.locator("#walkers .remove").last.click()
    settle(page)
    assert page.locator("#numbers .run").count() == 2


@pytest.mark.parametrize("example", [0, 2])
def test_a_phone_shows_everything_without_sliding_sideways(browser, address, example):  # noqa: F811
    size = {"width": 390, "height": 844}
    with opened(browser, f"{address}playground.html", viewport=size) as page:
        page.select_option("#example", str(example))
        settle(page)
        assert page.evaluate("document.documentElement.scrollWidth") == 390
        for box in page.locator("main button:visible, main input[type=number]:visible").all():
            if box.evaluate("b => !b.closest('#view, .tabs, #columns')"):
                place = box.bounding_box()
                assert place["x"] >= 0 and place["x"] + place["width"] <= 390
