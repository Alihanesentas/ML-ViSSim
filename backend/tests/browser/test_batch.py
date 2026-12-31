"""The ground that the rows of one step show."""

import pytest
from playwright.sync_api import expect
from test_flow import comes_to_rest
from test_page import address, browser, page, ready, shows  # noqa: F401

MARKED = "#fit circle[r='4']"


@pytest.fixture
def opened(page):  # noqa: F811
    page.select_option("#example", label="The cost of a single batch")
    expect(page.locator("#example-text")).not_to_have_text("", timeout=30000)
    ready(page)
    # One row of the first walker and 25 of the second.
    expect(page.locator(MARKED)).to_have_count(26)
    return page


def test_the_net_swings_with_every_step(opened):
    canvas, button = opened.locator("#surface"), opened.locator("#batch")
    expect(button).to_have_attribute("aria-pressed", "true")
    expect(opened.locator("#now")).to_have_text("0 of 60")
    comes_to_rest(canvas)
    shown = canvas.screenshot()
    first = opened.locator(MARKED).first.get_attribute("cx")
    button.click()
    expect(opened.locator(MARKED)).to_have_count(0)
    opened.wait_for_timeout(300)
    assert canvas.screenshot() != shown
    button.click()
    expect(opened.locator(MARKED)).to_have_count(26)
    opened.wait_for_timeout(300)
    shows(canvas, shown)
    opened.locator("#step").click()
    expect(opened.locator(MARKED).first).not_to_have_attribute("cx", first)


def test_later_steps_are_asked_for_when_they_come(opened):
    asked = []
    opened.on("request", lambda r: asked.append(r.url) if "batch_grounds" in r.url else None)
    # The first two parts of both walks are there: 60 steps.
    opened.evaluate(
        "const t = document.querySelector('#time'); t.value = 55;"
        "t.dispatchEvent(new Event('input'))"
    )
    expect(opened.locator("#now")).to_have_text("55 of 60")
    expect(opened.locator(MARKED)).to_have_count(26)
    assert not asked
    # After the last step nobody looks at any rows.
    opened.evaluate(
        "const t = document.querySelector('#time'); t.value = t.max;"
        "t.dispatchEvent(new Event('input'))"
    )
    expect(opened.locator(MARKED)).to_have_count(0)


def test_only_where_a_step_reads_a_few_rows(page):  # noqa: F811
    button = page.locator("#batch")
    expect(button).to_be_hidden()
    page.locator("#walkers select").first.select_option("StochasticGradientDescent")
    expect(button).to_be_visible(timeout=15000)
    page.locator("#view label", has_text="2D map").click()
    expect(button).to_be_hidden()
    page.locator("#view label", has_text="3D surface").click()
    expect(button).to_be_visible()
    page.locator("#swarm").click()
    expect(page.locator("#crowd")).to_be_visible(timeout=60000)
    expect(button).to_be_hidden()
