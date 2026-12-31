"""A small sign beside every control says what it is, and no control is without words."""

from contextlib import contextmanager

import pytest
from playwright.sync_api import expect
from test_page import SEEN, address, alone, browser  # noqa: F401

from labs import LABS

MISSING = "import('/js/core/help.js').then((help) => help.missing())"
READY = "document.querySelector('main .info') && !document.body.hasAttribute('aria-busy')"
PAGES = {
    "index.html": ("#model", "#source", "[data-name=loss] select"),
    "network.html": ("[data-name=shape] select", "[data-name=optimizer] select"),
    "clusters.html": ("[data-name=kind] select",),
    "borders.html": ("#method", "[data-name=kind] select"),
    "maze.html": (),
    "diffusion.html": ("[data-name=shape] select",),
    "gan.html": ("[data-name=loss] select", "[data-name=shape] select"),
    "attention.html": ("select[data-name=task]",),
    "race.html": ("#surface-of",),
    "compare-surfaces.html": ("#model", "[data-name=algorithm] select"),
    "physics.html": ("[data-name=algorithm] select",),
    "playground.html": (),
}


@contextmanager
def visited(browser, place, **settings):  # noqa: F811
    context = browser.new_context(**{"viewport": {"width": 1440, "height": 900}} | settings)
    page = context.new_page()
    page.add_init_script(SEEN)
    problems = []
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.goto(alone(place))
    page.wait_for_function(READY)
    yield page
    context.close()
    assert not problems


@pytest.mark.parametrize("place", PAGES)
def test_every_control_of_a_page_is_explained(browser, address, place):  # noqa: F811
    with visited(browser, f"{address}{place}") as page:
        assert page.evaluate(MISSING) == []
        # A choice can bring controls that were not there before.
        for menu in PAGES[place]:
            field = page.locator(menu).first
            if not field.is_visible():
                continue
            choices = field.locator("option:enabled").evaluate_all(
                "(all) => all.map((o) => o.value)"
            )
            for value in choices:
                field.select_option(value)
                page.wait_for_timeout(100)
                assert page.evaluate(MISSING) == [], value


@pytest.mark.parametrize("lab", LABS)
def test_every_control_of_a_lab_is_explained(browser, address, lab):  # noqa: F811
    with visited(browser, f"{address}lab.html?page={lab}") as page:
        assert page.evaluate(MISSING) == []


def test_the_words_come_with_pointer_and_keys_beside_the_control(browser, address):  # noqa: F811
    with visited(browser, f"{address}lab.html?page=swarms") as page:
        row, box = page.locator("[data-name=ground]"), page.locator("#info")
        sign = row.locator(".info")
        expect(box).to_be_hidden()
        sign.hover()
        expect(box).to_contain_text("function to be minimized")
        expect(box.locator(".on dt")).to_have_text(row.locator("option:checked").inner_text())
        a, b = box.bounding_box(), row.bounding_box()
        assert (
            a["x"] >= b["x"] + b["width"]
            or a["y"] >= b["y"] + b["height"]
            or a["y"] + a["height"] <= b["y"]
        )
        assert a["x"] >= 0 and a["y"] >= 0 and a["y"] + a["height"] <= 900
        page.mouse.move(800, 5)
        expect(box).to_be_hidden()
        # From the menu it is one step with the keyboard, and Escape closes it.
        row.locator("select").focus()
        page.keyboard.press("Tab")
        expect(sign).to_be_focused()
        expect(box).to_be_visible()
        page.keyboard.press("Escape")
        expect(box).to_be_hidden()
        # The sign is no part of the name of the control.
        assert row.locator("select").get_attribute("aria-label") == "Cost function"


OPACITY = "(sign) => Number(getComputedStyle(sign).opacity)"


def test_a_sign_appears_with_the_pointer_or_the_keyboard(browser, address):  # noqa: F811
    with visited(browser, f"{address}lab.html?page=swarms") as page:
        row = page.locator("[data-name=ground]")
        sign, other = row.locator(".info"), page.locator("[data-name=seed] .info").first
        page.mouse.move(800, 5)
        page.wait_for_function(
            "(e) => getComputedStyle(e).opacity === '0'", arg=sign.element_handle()
        )
        assert sign.is_visible() and sign.evaluate("(e) => e.tabIndex") == 0
        row.hover()
        page.wait_for_function(
            "(e) => getComputedStyle(e).opacity > 0.7", arg=sign.element_handle()
        )
        assert other.evaluate(OPACITY) == 0
        page.mouse.move(800, 5)
        row.locator("select").focus()
        page.wait_for_function(
            "(e) => getComputedStyle(e).opacity > 0.7", arg=sign.element_handle()
        )
    # A finger cannot hover: there every sign is seen, but faintly.
    phone = {"viewport": {"width": 390, "height": 844}, "is_mobile": True, "has_touch": True}
    with visited(browser, f"{address}lab.html?page=swarms", **phone) as page:
        found = page.locator("main .info").evaluate_all(f"(all) => all.map({OPACITY})")
        assert found and all(0.3 < value < 0.6 for value in found)


def test_a_tap_opens_the_words_on_a_phone(browser, address):  # noqa: F811
    phone = {"viewport": {"width": 390, "height": 844}, "is_mobile": True, "has_touch": True}
    with visited(browser, f"{address}index.html", **phone) as page:
        sign, box = page.locator("#look .info"), page.locator("#info")
        sign.tap()
        expect(box).to_be_visible()
        place = box.bounding_box()
        assert place["x"] >= 0 and place["x"] + place["width"] <= 390
        assert page.evaluate("document.documentElement.scrollWidth") <= 390
        sign.tap()
        expect(box).to_be_hidden()


@pytest.mark.parametrize("place", ("index.html", "diffusion.html", "lab.html?page=swarms"))
def test_the_sign_of_the_player_stands_in_the_line_of_the_time(browser, address, place):  # noqa: F811
    with visited(browser, address + place, viewport={"width": 390, "height": 844}) as page:
        sign = page.locator("#player > .info").bounding_box()
        time = page.locator("#time").bounding_box()
        assert sign["x"] >= time["x"] + time["width"]
        assert sign["y"] < time["y"] + time["height"] / 2 < sign["y"] + sign["height"]
