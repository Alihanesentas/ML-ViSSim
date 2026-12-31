"""The bowl that a step takes the ground for."""

import pytest
from playwright.sync_api import expect
from test_flow import comes_to_rest
from test_page import address, browser, page, ready, shows  # noqa: F401


def test_the_bowl_is_the_one_of_the_formula(page):  # noqa: F811
    """At its bottom it is flat, and the ring at 1 is as high as the place where it touches."""
    off = page.evaluate(
        """async () => {
            const { bowlOf } = await import(new URL("js/surface/bowl.js", location.href).href);
            const w = [1, 2], slope = [0.3, -0.7];
            const off = (bend) => {
                const [aa, ab, bb] = bend, bowl = bowlOf(w, slope, bend);
                const cost = (at) => {
                    const [x, y] = [at[0] - w[0], at[1] - w[1]];
                    const square = aa * x * x + 2 * ab * x * y + bb * y * y;
                    return slope[0] * x + slope[1] * y + square / 2;
                };
                const [a, b] = bowl.axes, along = (t, k) => Math.cos(t) * a[k] + Math.sin(t) * b[k];
                const ring = [0, 1, 2, 3, 4].map((t) =>
                    cost(bowl.bottom.map((middle, k) => middle + along(t, k))));
                return Math.max(Math.abs(cost(bowl.bottom) + bowl.drop), ...ring.map(Math.abs));
            };
            return [[2, 0, 2], [5, 1, 3], [1, -0.9, 1], [100, 3, 0.2]].map(off);
        }"""
    )
    assert off == pytest.approx([0, 0, 0, 0], abs=1e-10)


def test_the_bowl_comes_and_goes(page):  # noqa: F811
    canvas, button = page.locator("#surface"), page.locator("#bowl")
    page.select_option("#example", label="Local model of a step")
    expect(page.locator("#example-text")).not_to_have_text("", timeout=30000)
    ready(page)
    expect(button).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#now")).to_have_text("0 of 40")
    comes_to_rest(canvas)
    shown = canvas.screenshot()
    button.click()
    page.wait_for_timeout(300)
    hidden = canvas.screenshot()
    assert hidden != shown
    button.click()
    page.wait_for_timeout(300)
    shows(canvas, shown)
    # At the end of a walk there is no next step, so the button goes back to the first one.
    button.click()
    page.keyboard.press("r")
    page.evaluate(
        "const t = document.querySelector('#time'); t.value = t.max;"
        "t.dispatchEvent(new Event('input'))"
    )
    button.click()
    expect(page.locator("#now")).to_have_text("0 of 40")


def test_a_swarm_has_no_bowl(page):  # noqa: F811
    button = page.locator("#bowl")
    expect(button).to_be_enabled()
    page.locator("#swarm").click()
    expect(page.locator("#crowd")).to_be_visible(timeout=30000)
    expect(button).to_be_disabled()
    page.locator("#swarm").click()
    expect(button).to_be_enabled()
