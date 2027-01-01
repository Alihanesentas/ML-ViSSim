"""The lab on a phone: one screen at a time, a foot that stays, and panels that come from below."""

import re

import pytest
from playwright.sync_api import expect
from test_page import SEEN, address, browser  # noqa: F401

# What is left of the window of two usual phones once Chrome has put its bars around it.
SIZES = [(360, 656), (412, 771)]
READY = "!document.body.hasAttribute('aria-busy') && window.desk?.board.model"
OPEN = """["left", "right", "bottom"]
    .filter((name) => document.body.dataset[name] === "open").join()"""
STILL = """[document.documentElement.scrollWidth, document.documentElement.scrollHeight,
    scrollX, scrollY].join() === [innerWidth, innerHeight, 0, 0].join()"""
SMALL = """(places) => [...document.querySelectorAll(places)]
    .filter((one) => one.checkVisibility() && !one.matches(".info"))
    .map((one) => [one, one.getBoundingClientRect()])
    .filter(([, { width, height }]) => width < 43.5 || height < 43.5)
    .map(([one, { width, height }]) => `${one.title || one.textContent} ${width} x ${height}`)"""
# Letters below 13 px, apart from what stands above or below a sign of a formula.
TINY = """() => {
    const walk = document.createTreeWalker(document.querySelector("main"), NodeFilter.SHOW_TEXT);
    const found = [];
    while (walk.nextNode()) {
        const { parentElement: around, data } = walk.currentNode;
        if (!data.trim() || !around.checkVisibility({ visibilityProperty: true })) continue;
        const size = parseFloat(getComputedStyle(around).fontSize);
        if (size && size < 12.9 && !around.closest(".of, #small-formula, .as-symbols"))
            found.push(`${data} ${size}`);
    }
    return found;
}"""


@pytest.fixture(params=SIZES, ids=lambda size: f"{size[0]}")
def lab(browser, address, request):  # noqa: F811
    width, height = request.param
    context = browser.new_context(
        viewport={"width": width, "height": height},
        is_mobile=True,
        has_touch=True,
        device_scale_factor=2,
    )
    context.add_init_script(SEEN)
    page, problems = context.new_page(), []
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.goto(f"{address}playground.html")
    page.wait_for_function(READY, timeout=60_000)
    page.wait_for_timeout(400)
    yield page
    context.close()
    assert not problems


def drawn(page, start, way, steps=8):
    """A finger that goes from one place along a way."""
    finger = page.context.new_cdp_session(page)
    x, y = start

    def touch(kind, *points):
        finger.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": list(points)})

    touch("touchStart", {"x": x, "y": y})
    for k in range(1, steps + 1):
        touch("touchMove", {"x": x + way[0] * k / steps, "y": y + way[1] * k / steps})
    touch("touchEnd")
    page.wait_for_timeout(500)


def middle(page, place):
    box = page.locator(place).first.bounding_box()
    return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2


def foot(page, name):
    page.locator("#foot").get_by_role("button", name=name).tap()
    page.wait_for_timeout(400)


def seen(page):
    return page.locator(".screen:visible").evaluate_all(
        "all => all.filter((one) => !one.closest('#below')).map((one) => one.dataset.screen)"
    )


def test_one_screen_fills_the_window_and_nothing_else_scrolls(lab):
    assert seen(lab) == ["features"]
    for name, screen in (("Math", "maths"), ("Training", "training"), ("Features", "features")):
        lab.get_by_role("tab", name=name, exact=True).tap()
        lab.wait_for_timeout(300)
        assert seen(lab) == [screen]
        assert lab.evaluate(STILL)
        assert lab.evaluate(SMALL, "#foot button, #back, #play, #step, .docktabs [role=tab]") == []
        assert lab.evaluate(SMALL, ".screen header button") == []
        assert lab.evaluate(TINY) == []
    height = lab.viewport_size["height"]
    assert lab.locator("[data-screen=features]").bounding_box()["height"] > 0.65 * height
    bar = lab.locator("#timeline").bounding_box()
    assert abs(bar["y"] + bar["height"] - height) < 1


def test_the_charts_stand_two_beside_each_other(lab):
    places = lab.locator("[data-screen=features] .profiles input").evaluate_all(
        "all => all.map((one) => one.getBoundingClientRect().x)"
    )
    assert len(places) == 10 and len(set(places)) == 2


def test_the_panels_come_from_below_one_at_a_time(lab):
    for name, side in (("Settings", "left"), ("Screens", "right"), ("Log", "bottom")):
        foot(lab, name)
        assert lab.evaluate(OPEN) == side
        assert lab.evaluate(STILL)
        assert lab.evaluate(TINY) == []
    drawn(lab, middle(lab, "#below .grip"), (0, 30))
    assert lab.evaluate(OPEN) == "bottom"
    drawn(lab, middle(lab, "#below .grip"), (0, 140))
    assert lab.evaluate(OPEN) == ""
    foot(lab, "Settings")
    foot(lab, "Settings")
    assert lab.evaluate(OPEN) == ""


def test_the_settings_open_part_by_part(lab):
    foot(lab, "Settings")
    expect(lab.locator("#data-part .switch")).to_be_hidden()
    lab.get_by_role("button", name="Data", exact=True).tap()
    expect(lab.locator("#data-part .switch")).to_be_visible()
    lab.get_by_role("button", name="Training", exact=True).tap()
    expect(lab.locator("#walkers select").first).to_be_visible()


def test_a_finger_turns_the_surface_and_changes_the_screen(lab):
    lab.get_by_role("tab", name="Training", exact=True).tap()
    lab.wait_for_timeout(500)
    turn = "desk.open.find(({ kind }) => kind.name === 'training').screen.scene.cameras.space"
    turn += ".position.toArray()"
    before = lab.evaluate(turn)
    drawn(lab, middle(lab, "[data-screen=training] canvas"), (90, -50))
    assert lab.evaluate(turn) != before
    assert lab.evaluate(STILL)
    drawn(lab, middle(lab, "[data-screen=training] header .said"), (110, 4))
    assert seen(lab) == ["maths"]


def test_the_surface_fills_the_screen_and_lies_in_its_middle(lab):
    lab.get_by_role("tab", name="Training", exact=True).tap()
    lab.wait_for_timeout(1500)
    words = lab.locator("[data-screen=training] .labels span").evaluate_all(
        "all => all.map((one) => one.getBoundingClientRect().toJSON())"
    )
    room = lab.locator("[data-screen=training] canvas").bounding_box()
    left = min(word["left"] for word in words) - room["x"]
    right = room["x"] + room["width"] - max(word["right"] for word in words)
    assert left >= 0 and right >= 0
    assert min(left, right) < 0.12 * room["width"] and abs(left - right) < 0.12 * room["width"]


def test_a_new_screen_is_seen_and_the_layout_stays_one_for_a_desk(lab):
    foot(lab, "Screens")
    lab.locator("#shelf .good", has_text="Predictions").first.tap()
    lab.wait_for_timeout(500)
    assert lab.evaluate(OPEN) == ""
    assert seen(lab) == ["predictions"]
    assert lab.evaluate("JSON.stringify(desk.layout)").count("row") == 1
    lab.locator("[data-screen=predictions]").get_by_role("button", name="Close Predictions").tap()
    lab.wait_for_timeout(300)
    assert len(seen(lab)) == 1 and "predictions" not in seen(lab)


def test_the_formula_opens_as_large_as_the_window(lab):
    lab.locator("#small-formula").tap()
    expect(lab.locator("#formula-field")).to_be_visible()
    assert lab.locator("#bench").bounding_box()["y"] == 0
    assert lab.evaluate(STILL)
    lab.locator("#fold").tap()
    expect(lab.locator("#formula-field")).to_be_hidden()


def test_the_tour_opens_what_it_speaks_of(lab):
    foot(lab, "Settings")
    lab.locator("#tour").tap()
    card = lab.get_by_role("dialog")
    room = lab.viewport_size
    for step in range(1, 7):
        expect(card).to_contain_text(f"{step} of 6")
        lab.wait_for_timeout(500)
        ring, box = lab.locator("#ring").bounding_box(), card.bounding_box()
        assert 0 <= ring["y"] < room["height"] and ring["height"] > 20
        assert box["y"] >= 0 and box["y"] + box["height"] <= room["height"]
        card.get_by_role("button", name="Done" if step == 6 else "Next").tap()
    expect(card).to_have_count(0)


def added(lab, name):
    foot(lab, "Screens")
    lab.locator(".find input").fill(name)
    lab.locator("#shelf .good:visible").first.tap()
    lab.wait_for_timeout(500)


def test_the_line_at_the_top_speaks_of_what_is_seen(lab):
    formula, bearer = lab.locator("#small-formula"), lab.locator("#bearer")
    expect(formula).to_be_visible()
    added(lab, "Regression and uncertainty")
    expect(formula).to_be_hidden()
    expect(bearer).to_contain_text("Regression and uncertainty")
    lab.get_by_role("tab", name="Training", exact=True).tap()
    expect(formula).to_be_visible()
    expect(bearer).to_be_hidden()
    added(lab, "All rows with their values")
    assert seen(lab) == ["table"]
    expect(formula).to_be_hidden()
    expect(bearer).to_have_text(re.compile("Data.*rows, 10 features"))
    bearer.tap()
    expect(lab.locator("#data-part .switch")).to_be_visible()


def test_a_simulation_is_played_by_the_only_button_that_is_seen(lab):
    added(lab, "Regression and uncertainty")
    clock = "desk.open.find(({ kind }) => kind.name === 'curves')"
    lab.wait_for_function(f"{clock}.last > 5", timeout=30_000)
    expect(lab.locator("#play")).to_be_hidden()
    expect(lab.locator("#time")).to_be_hidden()
    play = lab.locator("[data-screen=curves] .own-bar button")
    play.tap()
    lab.wait_for_function(f"{clock}.clock.time > 2")
    assert lab.evaluate("page.state.time") == lab.evaluate("page.state.result.last")
    lab.get_by_role("tab", name="Features", exact=True).tap()
    expect(lab.locator("#play")).to_be_visible()


def test_the_settings_say_whose_they_are_beside_a_simulation(lab):
    foot(lab, "Settings")
    expect(lab.locator("#set-note")).to_be_hidden()
    foot(lab, "Settings")
    added(lab, "Regression and uncertainty")
    foot(lab, "Settings")
    lab.locator("#set-note").tap()
    expect(lab.locator("[data-screen=curves]")).to_have_class(re.compile("full"))


def test_two_fingers_do_not_enlarge_the_page(lab):
    finger, (x, y) = lab.context.new_cdp_session(lab), middle(lab, "#screens")
    for kind, wide in [("Start", 30), *(("Move", 30 + 12 * k) for k in range(1, 9)), ("End", 0)]:
        points = [{"x": x - wide, "y": y, "id": 0}, {"x": x + wide, "y": y, "id": 1}]
        what = {"type": f"touch{kind}", "touchPoints": points if wide else []}
        finger.send("Input.dispatchTouchEvent", what)
    lab.wait_for_timeout(400)
    assert lab.evaluate("visualViewport.scale") == 1


def test_a_sheet_goes_when_it_is_drawn_down_anywhere(lab):
    foot(lab, "Settings")
    drawn(lab, middle(lab, "#example-text"), (3, 200))
    assert lab.evaluate(OPEN) == ""
    foot(lab, "Screens")
    lab.evaluate("document.querySelector('.goods').scrollTop = 300")
    drawn(lab, middle(lab, "#shelf"), (3, 200))
    assert lab.evaluate(OPEN) == "right"


def test_the_way_back_closes_what_lies_over_the_desk(lab):
    there = lab.url.split("#")[0]
    for name in ("Settings", "Screens", "Log"):
        foot(lab, name)
        assert lab.evaluate(OPEN)
        lab.evaluate("history.back()")
        lab.wait_for_function(f"!{OPEN}")
    lab.locator("#small-formula").tap()
    expect(lab.locator("#formula-field")).to_be_visible()
    lab.evaluate("history.back()")
    expect(lab.locator("#formula-field")).to_be_hidden()
    assert lab.url.split("#")[0] == there


@pytest.mark.parametrize(
    ("width", "height", "mobile", "rotate"),
    [
        (920, 430, True, False),
        (430, 920, True, True),
        (1440, 900, False, False),
        (920, 430, False, False),
    ],
    ids=["landscape", "rotate", "desktop", "narrow-mouse"],
)
def test_training_canvas_pixel_ratio(browser, address, width, height, mobile, rotate):  # noqa: F811
    context = browser.new_context(
        viewport={"width": width, "height": height},
        is_mobile=mobile,
        has_touch=mobile,
        device_scale_factor=3,
    )
    try:
        context.add_init_script(SEEN)
        page = context.new_page()
        page.goto(f"{address}playground.html")
        page.wait_for_function(READY, timeout=60_000)
        if width <= 950:
            page.get_by_role("tab", name="Training", exact=True).click()
        canvas = page.locator("[data-screen=training] canvas").first
        expect(canvas).to_be_visible()
        quality = page.get_by_role("combobox", name="Rendering quality")
        if mobile:
            expect(quality).to_have_value("1.25")
        else:
            expect(quality).to_be_hidden()
        ratio = 1.25 if mobile else 2
        sized = """([canvas, ratio]) =>
            canvas.clientWidth > 0 && canvas.clientHeight > 0
            && canvas.width === Math.floor(canvas.clientWidth * ratio)
            && canvas.height === Math.floor(canvas.clientHeight * ratio)"""
        page.wait_for_function(sized, arg=[canvas.element_handle(), ratio])
        if mobile:
            for name, limit in [("Performance", 1), ("Quality", 2), ("Balanced", 1.25)]:
                quality.select_option(label=f"{name} · {limit}×")
                page.wait_for_function(sized, arg=[canvas.element_handle(), limit])
        if rotate:
            portrait_width = canvas.evaluate("canvas => canvas.clientWidth")
            page.set_viewport_size({"width": 920, "height": 430})
            page.wait_for_function(
                "([canvas, width]) => canvas.clientWidth > width",
                arg=[canvas.element_handle(), portrait_width],
            )
            page.wait_for_function(sized, arg=[canvas.element_handle(), ratio])
            # Cross the phone layout breakpoint in both directions.
            page.set_viewport_size({"width": 960, "height": 430})
            page.wait_for_function(sized, arg=[canvas.element_handle(), 2])
            page.set_viewport_size({"width": 920, "height": 430})
            page.wait_for_function(sized, arg=[canvas.element_handle(), ratio])
    finally:
        context.close()
