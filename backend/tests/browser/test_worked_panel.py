"""The tab with the formula of a step, and the notebook that can be saved there."""

import json

from playwright.sync_api import expect
from test_page import address, browser, opened, page, ready  # noqa: F401


def open_step(page, step):  # noqa: F811
    page.locator("#tab-worked").click()
    page.locator("#time").evaluate(
        "(slider, step) => { slider.value = step; slider.dispatchEvent(new Event('input')); }", step
    )


def test_a_step_is_written_out_with_its_numbers(page):  # noqa: F811
    open_step(page, 3)
    expect(page.locator("#worked-note")).to_have_text(
        "Step 3: the update that led to the current iterate."
    )
    last = page.locator("#worked li").last
    expect(last).to_contain_text("w = w − rate · g")
    # The line ends where the ball stands.
    shown = page.locator("#numbers .run").first.locator("dd").nth(3).inner_text()
    ends = last.locator("b").inner_text().strip("()").split(", ")[0]
    assert abs(float(ends.replace("−", "-")) - float(shown.replace("−", "-"))) < 1e-4


def test_the_lines_follow_the_ball_and_the_algorithm(page):  # noqa: F811
    open_step(page, 0)
    expect(page.locator("#worked-note")).to_have_text("Step 1, the next update.")
    page.locator("#step").click()
    page.locator("#step").click()
    expect(page.locator("#worked-note")).to_have_text(
        "Step 2: the update that led to the current iterate."
    )
    page.locator("#worked-for label").nth(1).click()
    expect(page.locator("#worked li").nth(1)).to_contain_text("momentum · v − rate · g")


def test_many_places_at_once_are_not_written_out(page):  # noqa: F811
    page.locator("#walkers select[aria-label=Algorithm]").first.select_option("CMAES")
    ready(page)
    page.locator("#tab-worked").click()
    expect(page.locator("#worked-note")).to_contain_text("evaluates many points per step")
    expect(page.locator("#worked li")).to_have_count(0)


def test_the_notebook_ends_where_the_page_does(page):  # noqa: F811
    page.locator("#tab-worked").click()
    with page.expect_download() as saved:
        page.locator("#notebook").click()
    assert saved.value.suggested_filename == "ml-vissim.ipynb"
    content = json.loads(saved.value.path().read_text("utf-8"))
    names = {}
    for cell in content["cells"]:
        code = "".join(cell["source"])
        if cell["cell_type"] == "code" and "matplotlib" not in code and "torch" not in code:
            exec(code, names)  # noqa: S102
    assert len(names["walks"]) == 2
    path = names["walks"][next(iter(names["walks"]))]
    page.locator("#time").press("End")
    shown = page.locator("#numbers .run").first.locator("dd").nth(3).inner_text()
    assert abs(path[-1][0] - float(shown.replace("−", "-"))) < 1e-6


def test_the_panel_fits_on_a_phone(browser, address):  # noqa: F811
    with opened(browser, address, viewport={"width": 390, "height": 844}) as page:  # noqa: F811
        open_step(page, 5)
        expect(page.locator("#worked li").first).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth") <= 390
