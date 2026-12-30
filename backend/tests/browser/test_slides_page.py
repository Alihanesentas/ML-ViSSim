"""The slides: what there is to see, each with a simulation that plays."""

import pytest
from playwright.sync_api import expect
from test_page import address, browser  # noqa: F401

SIZES = {"desk": (1440, 900), "phone": (390, 760), "small": (360, 640), "side": (844, 390)}


@pytest.fixture
def visit(browser, address):  # noqa: F811
    pages, problems = [], []

    def open_page(size="desk", **settings):
        width, height = SIZES[size]
        page = browser.new_context(
            viewport={"width": width, "height": height},
            has_touch=size != "desk",
            is_mobile=size != "desk",
            **{"reduced_motion": "reduce"} | settings,
        ).new_page()
        page.on("pageerror", lambda error: problems.append(str(error)))
        page.goto(f"{address}slides.html")
        pages.append(page)
        return page

    yield open_page
    for page in pages:
        page.context.close()
    assert not problems


def on(page, number):
    """The slide with this number, once its picture is there."""
    slide = page.locator(f"#slide-{number}")
    expect(page.locator(".slide:not([inert])")).to_have_id(f"slide-{number}")
    if number < 6:
        expect(slide.locator(".player")).to_be_visible(timeout=30_000)
    return slide


@pytest.mark.parametrize("size", SIZES)
def test_every_slide_has_a_picture_and_fits(visit, size):
    page = visit(size)
    for number in range(7):
        slide = on(page, number)
        expect(slide.get_by_role("heading").first).to_be_in_viewport(ratio=1)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        if number < 6:
            assert slide.locator(".stage").bounding_box()["height"] >= 180
            expect(slide.locator(".readout dd").last).not_to_be_empty()
            expect(slide.get_by_role("link", name="Open")).to_be_visible()
            page.locator("footer .next").click()
    expect(page.locator("footer .next")).to_be_hidden()
    assert page.locator(".categories a").count() == 58


def test_keys_buttons_and_names_lead_to_a_slide(visit):
    page = visit()
    on(page, 0)
    page.keyboard.press("ArrowRight")
    on(page, 1)
    page.keyboard.press("ArrowLeft")
    on(page, 0)
    page.locator("footer nav").get_by_role("button", name="PINN").click()
    on(page, 4)
    page.locator("footer .back").click()
    on(page, 3)
    page.set_viewport_size({"width": 1100, "height": 800})
    on(page, 3)


def test_a_picture_plays_once_and_nothing_moves_on(visit):
    page = visit(reduced_motion="no-preference")
    slide = on(page, 0)
    expect(slide.locator("output")).to_have_text("Step 120", timeout=60_000)
    expect(slide.get_by_role("button", name="Play")).to_be_visible()
    page.wait_for_timeout(1000)
    on(page, 0)
    slide.get_by_role("button", name="Play").click()
    slide.get_by_role("button", name="Pause").click()
    expect(slide.locator("output")).not_to_have_text("Step 120")


def test_who_wants_no_movement_sees_the_end(visit):
    slide = on(visit(), 0)
    expect(slide.locator("output")).to_have_text("Step 120")
    expect(slide.get_by_role("button", name="Play")).to_be_visible()
    texts = slide.locator(".readout dd").all_inner_texts()
    assert [text.split("\n")[-1] for text in texts[1:]] == [
        "local minimum",
        "lowest point",
        "local minimum",
    ]


def test_the_walks_are_those_of_the_backend(visit, address):  # noqa: F811
    page = visit()
    walks = page.evaluate("import('/js/slides/walk.js').then((m) => m.walks([-2, 4.3]))")
    rates = {
        "GradientDescent": {"learning_rate": 0.01},
        "Momentum": {"learning_rate": 0.01, "momentum": 0.9},
        "Adam": {"learning_rate": 0.1},
    }
    for walk, (name, settings) in zip(walks, rates.items(), strict=True):
        answer = page.request.post(
            f"{address}run_simulation",
            data={
                "model": "styblinski_tang",
                "data_id": "default_data",
                "algorithm": name,
                "hyperparameters": settings,
                "start": [-2, 4.3],
                "max_steps": 120,
            },
        ).json()
        for axis in ("w0", "w1", "cost"):
            told = answer[axis]
            assert walk[axis][: len(told)] == pytest.approx(told, abs=1e-6)


def test_a_click_sets_another_start(visit):
    page = visit()
    slide = on(page, 0)
    before = slide.locator(".readout").inner_text()
    box = slide.locator(".stage").bounding_box()
    page.mouse.click(box["x"] + box["width"] * 0.62, box["y"] + box["height"] * 0.42)
    slide.locator("input").fill("60")
    expect(slide.locator(".readout")).not_to_have_text(before)


def test_the_look_changes_in_place(visit):
    page = visit()
    slide = on(page, 0)
    page.locator("#theme").click()
    expect(page.locator("html")).to_have_attribute("data-theme", "light")
    expect(slide.locator(".stage canvas")).to_have_count(1)
    expect(slide.locator("output")).to_have_text("Step 120")
