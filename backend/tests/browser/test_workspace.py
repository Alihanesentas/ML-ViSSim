"""Checks for the library and controls shared across simulations."""

from playwright.sync_api import expect
from test_page import SEEN, address, browser  # noqa: F401


def test_library_search_and_learn(browser, address):  # noqa: F811
    page = browser.new_page()
    try:
        page.goto(address + "simulations.html")
        page.locator("#find-lab").fill("Kalman")
        expect(page.locator("#matches a").first).to_contain_text("Kalman")
        expect(page.locator("#index")).to_be_hidden()
        page.locator("#find-lab").fill("")
        expect(page.locator("#index")).to_be_visible()
        page.locator(".learn-menu summary").click()
        expect(page.locator(".learn-menu a[href='intro.html']")).to_be_visible()
    finally:
        page.close()


def test_workspace_layout_and_presentation(browser, address):  # noqa: F811
    page = browser.new_page(viewport={"width": 1366, "height": 820})
    try:
        page.add_init_script(SEEN)
        page.goto(address + "lab.html?page=curves")
        page.locator(".desk-launch").click()
        page.get_by_text("Comfortable controls", exact=True).click()
        expect(page.locator("main.roomy")).to_be_visible()
        page.reload()
        expect(page.locator("main.roomy")).to_be_visible()
        page.keyboard.press("Control+k")
        page.get_by_text("Presentation mode", exact=True).click()
        expect(page.locator(".exit-view")).to_be_visible()
        page.keyboard.press("Escape")
        expect(page.locator(".exit-view")).to_be_hidden()
        expect(page.locator("#setup")).to_be_visible()
    finally:
        page.close()


def test_saved_run_compares_with_changed_method(browser, address):  # noqa: F811
    page = browser.new_page(viewport={"width": 1366, "height": 820})
    try:
        page.add_init_script(SEEN)
        page.goto(address + "lab.html?page=curves")
        page.wait_for_function(
            "location.hash.length > 1 && !document.body.hasAttribute('aria-busy')"
        )
        page.locator(".run-actions button").first.click()
        name = page.get_by_label("Experiment name")
        name.fill("Trial 1")
        name.press("Enter")
        expect(page.locator(".saved-tabs")).to_contain_text("Trial 1")
        page.keyboard.press("Escape")
        page.locator("#method").select_option(index=1)
        page.wait_for_function("!document.body.hasAttribute('aria-busy')")
        page.locator(".run-actions button").last.click()
        expect(page.locator(".parameter-diff")).to_contain_text("Method")
        page.get_by_role("button", name="Remove", exact=True).click()
        expect(page.locator(".saved-tabs button")).to_have_count(0)
    finally:
        page.close()


def test_chart_can_seek_in_offline_lab(browser):  # noqa: F811
    """The single-file demo should work without a local HTTP server."""
    from pathlib import Path

    import pytest

    demo = Path(__file__).resolve().parents[3] / "ML-ViSSim-Lab.html"
    if not demo.exists():
        pytest.skip("Run python3 preview/build.py to test the single-file example")
    page = browser.new_page(viewport={"width": 1366, "height": 820})
    try:
        page.goto(demo.as_uri())
        expect(page.locator("#now")).to_have_text("Step 80 of 80")
        chart = page.locator("#charts svg").first
        chart.locator("rect:has(title)").click()
        expect(page.locator("#now")).to_have_text("Step 40 of 80")
        page.locator(".run-actions button").first.click()
        page.get_by_label("Experiment name").press("Enter")
        page.keyboard.press("Escape")
        page.locator("#reset").click()
        page.locator(".run-actions button").last.click()
        expect(page.locator(".step-warning")).to_be_visible()
    finally:
        page.close()
