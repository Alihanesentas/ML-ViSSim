"""Values beyond the sliders, runs that fail on purpose, and how the page says it."""

from playwright.sync_api import expect
from test_lab_page import open_lab, page, plan, ready  # noqa: F401
from test_page import address, browser  # noqa: F401


def typed(page, name, value):  # noqa: F811
    field = page.locator(f".setting[data-name={name}] input[type=number]")
    field.fill(str(value))
    field.press("Enter")
    return field


def test_a_rate_beyond_the_slider_runs_and_is_said_to_diverge(page, address):  # noqa: F811
    open_lab(page, address, "curves", method="boosting")
    line = page.locator("#outcome")
    expect(line).to_contain_text("Still moving.")
    expect(line).to_contain_text("Stable for ν < 2, here ν = 0.2.")
    assert not page.locator("#outcome .over").count()
    typed(page, "rate", 2.1)
    expect(line).to_contain_text("Diverged at step 50.")
    expect(page.locator("#outcome .over")).to_have_text("Stable for ν < 2, here ν = 2.1.")
    row = page.locator(".setting[data-name=rate]")
    expect(row).to_have_class("setting beyond")
    # The handle waits at its end, and dragging it brings the value back into its range.
    assert row.locator("input[type=range]").input_value() == "1"
    assert plan(page)["rate"] == 2.1
    row.locator("input[type=range]").fill("0.5")
    expect(row).to_have_class("setting")
    expect(line).to_contain_text("Still moving.")


def test_a_refused_value_says_the_limit_and_why(page, address):  # noqa: F811
    open_lab(page, address, "tables", method="one_by_one")
    field = typed(page, "rate", 9)
    told = field.evaluate("(one) => one.validationMessage")
    assert told == "At most 2: beyond it the factors overflow in the first epochs."
    assert plan(page)["rate"] == 0.1
    typed(page, "rate", 0.3)
    expect(page.locator("#scores strong").first).to_be_visible()
    assert field.evaluate("(one) => one.validationMessage") == ""
    page.wait_for_function("decodeURIComponent(location.hash).includes('\"rate\":0.3')")


def test_an_address_may_hold_a_value_beyond_the_slider(page, address):  # noqa: F811
    open_lab(page, address, "sampling", method="rolling", hill="ridge", size=2)
    assert page.locator(".setting[data-name=size] input[type=number]").input_value() == "2"
    expect(page.locator("#outcome .over")).to_contain_text("2/√λ_max = 0.4, here ε = 2.")
    # One that no run takes is left out.
    open_lab(page, address, "tables", method="one_by_one", rate=99)
    page.reload()
    ready(page)
    assert page.locator(".setting[data-name=rate] input[type=number]").input_value() == "0.1"


def test_an_example_that_fails_is_shown_up_to_where_it_ends(page, address):  # noqa: F811
    open_lab(page, address, "tables")
    page.locator("#example").select_option(label="Learning rate too large")
    expect(page.locator("#outcome")).to_contain_text("Diverged at step 24.")
    expect(page.locator("#now")).to_contain_text("23")
    expect(page.locator("#example-text")).to_contain_text("For 23 epochs")


def test_a_movement_in_time_has_no_outcome(page, address):  # noqa: F811
    open_lab(page, address, "energy")
    expect(page.locator("#outcome")).to_be_hidden()
