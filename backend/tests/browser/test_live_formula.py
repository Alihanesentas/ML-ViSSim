"""The slide "Your formula" calculates in the page. Here the backend does the same."""

import json
import re

import numpy as np
import pytest
from playwright.sync_api import expect
from test_intro_page import go, open_at, rests  # noqa: F401
from test_page import address, browser  # noqa: F401

from tests.unit import record_intro as record

SLIDE = ".slide[data-show=formula]"
WALK = """async ([kind, sample, loss, start, rate]) => {
    const { fit } = await import("/js/intro/live/formula.js");
    const { rowsOf } = await import("/js/intro/models.js");
    const sine = await (await fetch("/assets/intro/sine.json")).json();
    const [rows, held] = ["t", "v"].map((part) => rowsOf(sine, sample, part));
    return fit({ kind, rows, held, start, rate, steps: 60, loss });
}"""


@pytest.mark.parametrize(
    ("kind", "sample", "loss", "start", "rate"),
    [
        ("sine", "clean", "squared", [1, 1.2], 0.05),
        ("sine", "clean", "squared", [1, 0.5], 0.05),
        ("sine", "clean", "squared", [-2, 4], 1.5),
        ("shifted", "clean", "squared", [1, 1.2, 0], 0.05),
        ("line", "clean", "squared", [1, 0.5], 0.3),
        ("sine", "outliers", "squared", [1, 1.2], 0.05),
        ("sine", "outliers", "absolute", [1, 1.2], 0.05),
        ("shifted", "outliers", "absolute", [1, 1.2, 0], 0.05),
        ("line", "clean", "absolute", [1, 0.5], 0.05),
    ],
)
def test_the_page_walks_as_the_backend_does(
    browser,  # noqa: F811
    address,  # noqa: F811
    kind,
    sample,
    loss,
    start,
    rate,
):
    run = record.fitted(sample, kind, loss, start, rate)
    # Any small file of the page will do: only the calculation is asked.
    page = browser.new_page()
    page.goto(f"{address}assets/intro/sine.json")
    found = page.evaluate(WALK, [kind, sample, loss, start, rate])
    page.close()
    for name in ("path", "cost", "valid"):
        np.testing.assert_allclose(found[name], run[name], rtol=1e-6, atol=1e-6)


def cost(page) -> float:
    told = page.locator("#told").inner_text()
    return float(re.search(r"cost ([\d.]+)", told)[1])


def ready(open_at, size="desk"):  # noqa: F811
    page = open_at(size)
    go(page, 1)
    expect(page.locator(f"{SLIDE} .line")).to_have_count(5)
    return page


def place(page, x, y):
    """Where a pair of numbers of the picture lies in the window."""
    box = page.locator(f"{SLIDE} .picture").bounding_box()
    left, right = box["x"] + 52, box["x"] + box["width"] - 28
    above, below = box["y"] + 56, box["y"] + box["height"] - 36
    return left + (right - left) * (x + 3.1) / 6.2, below - (below - above) * (y + 3) / 6


def test_a_point_that_is_dragged_moves_everything(open_at):  # noqa: F811
    page = ready(open_at)
    before, lines = cost(page), page.locator(f"{SLIDE} .line").all_inner_texts()
    assert before < 0.05
    # The first row of the training that stands alone enough to be taken hold of
    x, y = page.evaluate(
        """async () => {
            const kept = await (await fetch("assets/intro/sine.json")).json();
            const k = kept.x.findIndex((x, n) => kept.parts[n] === "t" && x > 1.5 && x < 1.9);
            return [kept.x[k], kept.y.clean[k]];
        }"""
    )
    page.mouse.move(*place(page, x, y))
    page.mouse.down()
    page.mouse.move(*place(page, x, 2.5), steps=6)
    page.mouse.up()
    page.wait_for_function(
        "(c) => !document.getElementById('told').textContent.endsWith(c)", arg=str(before)
    )
    assert cost(page) > before
    after = page.locator(f"{SLIDE} .line").all_inner_texts()
    assert after != lines and "2.5" in after[1].replace("2.49", "2.5").replace("2.51", "2.5")
    # And the way back
    page.locator(f"{SLIDE} .past button", has_text="Undo").click()
    page.wait_for_function(
        "(c) => document.getElementById('told').textContent.endsWith(c)", arg=f"{before}"
    )
    page.keyboard.press("Control+Shift+z")
    page.wait_for_function(
        "(c) => !document.getElementById('told').textContent.endsWith(c)", arg=f"{before}"
    )
    page.locator(f"{SLIDE} .past button", has_text="Start over").click()
    page.wait_for_function(
        "(c) => document.getElementById('told').textContent.endsWith(c)", arg=f"{before}"
    )


def test_the_numbers_of_the_calculation_give_its_results(open_at):  # noqa: F811
    page = ready(open_at)
    texts = [one.replace("−", "-") for one in page.locator(f"{SLIDE} .line").all_inner_texts()]
    parts = [text.split("\n") for text in texts]
    a, b, x = map(
        float, re.match(r"([-\d.]+) · sin\(([-\d.]+) · \(?([-\d.]+)\)?\)", parts[0][2]).groups()
    )
    p = float(parts[0][1])
    assert p == pytest.approx(a * np.sin(b * x), abs=0.02)
    left, right = re.match(r"([-\d.]+) - \(?([-\d.]+)\)?", parts[1][2]).groups()
    assert float(parts[1][1]) == pytest.approx(float(left) - float(right), abs=0.02)


def test_a_slider_shows_what_it_would_do(open_at):  # noqa: F811
    page = ready(open_at)
    sliders = page.locator(f"{SLIDE} .setting [type=range]")
    expect(sliders).to_have_count(3)
    for one in range(3):
        expect(sliders.nth(one)).to_have_attribute("data-known", "")
    # A start in another valley ends there, with a higher cost.
    good = cost(page)
    field = page.locator(f"{SLIDE} .setting[data-name=b] [type=number]")
    field.fill("0.5")
    field.press("Enter")
    page.wait_for_function(
        "(c) => !document.getElementById('told').textContent.endsWith(c)", arg=f"{good}"
    )
    assert cost(page) > 10 * good
    expect(page.locator(f"{SLIDE} .trace path[opacity]").first).to_be_attached()


def test_steps_and_chart_move_the_time(open_at):  # noqa: F811
    page = ready(open_at)
    end = cost(page)
    page.locator("#less").click()
    page.locator("#less").click()
    earlier = float(page.locator("#time").input_value())
    assert 900 < earlier < 1000
    page.locator("#more").click()
    assert earlier < float(page.locator("#time").input_value()) < 1000
    box = page.locator(f"{SLIDE} .trace").bounding_box()
    page.mouse.click(box["x"] + 62, box["y"] + box["height"] / 2)
    assert cost(page) > 5 * end


def test_a_finger_drags_a_point_and_the_slide_stays(open_at):  # noqa: F811
    page = ready(open_at, "phone")
    before, session = cost(page), page.context.new_cdp_session(page)
    spot = page.evaluate(
        """async () => {
            const kept = await (await fetch("assets/intro/sine.json")).json();
            const k = kept.x.findIndex((x, n) => kept.parts[n] === "t" && x > 1.5 && x < 1.9);
            return [kept.x[k], kept.y.clean[k]];
        }"""
    )
    box = page.locator(f"{SLIDE} .picture").bounding_box()
    left, right, above, below = (
        box["x"] + 38,
        box["x"] + box["width"] - 16,
        box["y"] + 84,
        box["y"] + box["height"] - 28,
    )
    x, y = (
        left + (right - left) * (spot[0] + 3.1) / 6.2,
        below - (below - above) * (spot[1] + 3) / 6,
    )

    def finger(kind, *points):
        session.send(
            "Input.dispatchTouchEvent",
            {"type": kind, "touchPoints": [{"x": a, "y": b} for a, b in points]},
        )

    finger("touchStart", (x, y))
    for step in range(1, 9):
        finger("touchMove", (x - 4 * step, y - 9 * step))
        page.wait_for_timeout(16)
    finger("touchEnd")
    page.wait_for_function(
        "(c) => !document.getElementById('told').textContent.endsWith(c)", arg=f"{before}"
    )
    rests(page, 1)
    assert cost(page) > before


def test_the_recorded_rows_are_those_of_the_page():
    kept = json.loads(record.FILE.read_text("utf-8"))
    assert kept["x"] == record.tables()["clean"][0].tolist()
