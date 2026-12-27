"""The tab with the loss as plain curves."""

from playwright.sync_api import expect
from test_page import address, browser, page, ready  # noqa: F401


def ball(page, chart, k=0):  # noqa: F811
    dot = page.locator(f"{chart} g[clip-path] > g > circle").nth(k)
    return [float(dot.get_attribute(name)) for name in ("cx", "cy")]


def test_the_curves_follow_the_ball(page):  # noqa: F811
    page.click("#reset")
    page.click("#tab-slices")
    # Two algorithms: a curve and a tangent for each, and one dot.
    for chart in ("#cut0", "#cut1"):
        expect(page.locator(f"{chart} path")).to_have_count(4)
        expect(page.locator(f"{chart} circle")).to_have_count(2)
    expect(page.locator("#row-loss path")).to_have_count(1)
    assert page.locator("#row-loss circle").count() > 200
    x, _ = ball(page, "#cut0")
    page.locator("#time").evaluate(
        "time => { time.value = time.max; time.dispatchEvent(new Event('input')); }"
    )
    lowest = page.locator("#cut0 .reference")
    page.wait_for_function(
        """() => {
            const part = (name) => document.querySelector(`#cut0 ${name}`);
            const at = (name, key) => Number(part(name)?.getAttribute(key));
            return Math.abs(at("g[clip-path] > g > circle", "cx") - at(".reference", "x1")) < 4;
        }"""
    )
    assert abs(x - float(lowest.get_attribute("x1"))) > 20


def test_a_surface_without_data_has_two_curves(page):  # noqa: F811
    page.click("#tab-slices")
    page.select_option("#model", label="Four valleys (Himmelblau)")
    expect(page.locator("#row-loss")).to_be_hidden()
    ready(page)
    expect(page.locator("#cut1 path")).to_have_count(4)
