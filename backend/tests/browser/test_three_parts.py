"""Training, validation and test rows in the lab: the bar that shares them out, and two curves."""

import math
import random

import pytest
from playwright.sync_api import expect
from test_page import SEEN, address, browser  # noqa: F401

READY = "!document.body.hasAttribute('aria-busy') && window.desk?.board.model"
RUN = "desk.board.model.curves[0]"


def table(count):
    """A noisy wave over one column."""
    dice, lines = random.Random(1), ["hour,load"]
    for _ in range(count):
        x = dice.uniform(-3, 3)
        lines.append(f"{x:.3f},{math.sin(1.6 * x) + dice.gauss(0, 0.45):.3f}")
    return "\n".join(lines)


@pytest.fixture(params=[(1440, 900), (390, 780)], ids=["desktop", "phone"])
def lab(browser, address, request):  # noqa: F811
    width, height = request.param
    phone = width < 640
    context = browser.new_context(
        viewport={"width": width, "height": height}, is_mobile=phone, has_touch=phone
    )
    context.add_init_script(SEEN)
    page, problems = context.new_page(), []
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.goto(f"{address}playground.html")
    ready(page)
    yield page
    context.close()
    assert not problems


def ready(page):
    page.wait_for_timeout(200)
    page.wait_for_function(READY, timeout=60_000)


def bring(page, count):
    with page.expect_response("**/run_playground", timeout=60_000):
        page.set_input_files(
            "#file",
            {"name": "load.csv", "mimeType": "text/csv", "buffer": table(count).encode()},
        )
    ready(page)
    # The settings are open on a computer, and folded or below the picture on a phone.
    page.evaluate("page.state && (document.body.dataset.left = 'open')")
    page.evaluate("document.querySelector('#data-part').classList.remove('shut')")


def shares(page):
    """The name, the percent and the rows of every part."""
    return page.locator("#table-split .split-parts > div").evaluate_all(
        """(all) => all.map((one) => [one.className,
            Number(one.querySelector("input, output").value),
            parseInt(one.querySelector("small").textContent)])"""
    )


def drag(page, part, by):
    """Moves a border by a part of the bar."""
    bar = page.locator("#table-split .split-bar")
    bar.scroll_into_view_if_needed()
    box, at = bar.bounding_box(), page.locator(f"#table-split [data-part={part}]").bounding_box()
    x, y = at["x"] + at["width"] / 2, box["y"] + box["height"] / 2
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + by * box["width"] / 2, y, steps=3)
    page.mouse.move(x + by * box["width"], y, steps=3)
    with page.expect_response("**/run_playground", timeout=60_000):
        page.mouse.up()
    ready(page)


def test_a_table_begins_with_three_parts_and_its_borders_can_be_moved(lab):
    bring(lab, 60)
    assert shares(lab) == [["train", 60, 36], ["validation", 20, 12], ["test", 20, 12]]
    drag(lab, "validation", -0.1)
    assert shares(lab) == [["train", 50, 30], ["validation", 30, 18], ["test", 20, 12]]
    drag(lab, "test", 0.1)
    assert shares(lab) == [["train", 50, 30], ["validation", 40, 24], ["test", 10, 6]]
    # What the bar says is what the backend has done.
    assert lab.evaluate("[desk.board.table.rows, desk.board.table.valid.count]") == [30, 24]


def test_without_validation_rows_the_border_goes_both_ways(lab):
    bring(lab, 30)
    assert shares(lab) == [["train", 80, 24], ["validation", 0, 0], ["test", 20, 6]]
    assert lab.evaluate(f"{RUN}.valid") is None
    drag(lab, "test", 0.1)
    assert [one[1] for one in shares(lab)] == [90, 0, 10]
    drag(lab, "test", -0.2)
    assert [one[1] for one in shares(lab)] == [70, 20, 10]


def test_the_keys_move_a_border_and_a_share_can_be_typed(lab):
    bring(lab, 100)
    border = lab.get_by_role("slider", name="Border between train and validation")
    before = lab.evaluate("desk.board.step")
    with lab.expect_response("**/run_playground"):
        border.press("ArrowRight")
    ready(lab)
    assert [one[1] for one in shares(lab)] == [61, 19, 20]
    assert lab.evaluate("desk.board.step") == before
    box = lab.get_by_label("Test share in percent")
    with lab.expect_response("**/run_playground"):
        box.fill("30")
        box.press("Enter")
    ready(lab)
    assert [one[1] for one in shares(lab)] == [51, 19, 30]


def test_a_part_that_is_too_small_says_so(lab):
    bring(lab, 60)
    box = lab.get_by_label("Validation share in percent")
    with lab.expect_response("**/run_playground"):
        box.fill("5")
        box.press("Enter")
    expect(lab.locator("#table-split .validation small")).to_have_text("3 rows, too few")
    expect(lab.locator("#message")).to_contain_text("too few for this split")
    with lab.expect_response("**/run_playground"):
        box.fill("0")
        box.press("Enter")
    ready(lab)
    expect(lab.locator("#message")).to_be_empty()
    expect(lab.locator("#table-split .few")).to_have_count(0)


def test_the_loss_shows_both_curves_and_the_lowest_validation_cost(lab):
    bring(lab, 60)
    lab.get_by_role("button", name="Show the train and validation cost").click()
    lab.wait_for_timeout(400)
    screen = lab.locator("[data-screen=loss]")
    expect(screen).to_be_visible()
    expect(screen.get_by_label("Shown")).to_have_value("split")
    expect(screen.locator("tspan")).to_have_text(["train", "validation"])
    best = lab.evaluate(f"{RUN}.valid.indexOf(Math.min(...{RUN}.valid))")
    expect(screen.locator(".said")).to_contain_text(f"step {best} of")
    expect(screen.locator("svg.plot")).to_contain_text(f"lowest validation cost, step {best}")
    # A click on the mark goes to that step.
    screen.locator("svg.plot circle[fill=transparent]").click(force=True)
    assert lab.evaluate("desk.board.step") == best
    told = "desk.open.find(({ kind }) => kind.name === 'loss').screen.math(desk.board)"
    leads = lab.evaluate(f"{told}.map(({{ lead }}) => lead)")
    assert leads == [f"Cost, step {best}", "Lowest validation cost"]
    # Without validation rows there are the terms of the cost again.
    lab.evaluate("document.body.dataset.left = 'open'")
    with lab.expect_response("**/run_playground"):
        lab.get_by_label("Validation share in percent").evaluate(
            "one => { one.value = 0; one.dispatchEvent(new Event('change')); }"
        )
    ready(lab)
    lab.wait_for_timeout(200)
    assert "split" not in screen.locator("option").evaluate_all("all => all.map((o) => o.value)")


def test_rows_from_a_formula_have_validation_rows_only_if_wanted(lab):
    assert lab.evaluate(f"{RUN}.valid") is None
    lab.evaluate("document.querySelector('#data-part').classList.remove('shut')")
    lab.evaluate("document.body.dataset.left = 'open'")
    expect(lab.locator("#made-split .split-parts > div")).to_have_count(2)
    with lab.expect_response("**/run_playground"):
        lab.get_by_label("Validation share in percent").evaluate(
            "one => { one.value = 25; one.dispatchEvent(new Event('change')); }"
        )
    ready(lab)
    rows = lab.evaluate("[desk.board.table.rows, desk.board.table.valid.count]")
    assert rows[1] == round(0.25 * sum(rows))
    # It is part of the address.
    lab.reload()
    ready(lab)
    assert lab.evaluate("[desk.board.table.rows, desk.board.table.valid.count]") == rows
