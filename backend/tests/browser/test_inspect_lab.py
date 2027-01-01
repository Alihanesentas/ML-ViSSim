"""Asking in the picture of a lab how the value at a place was calculated."""

from playwright.sync_api import expect
from test_lab_page import open_lab, page, plan, to_part  # noqa: F401
from test_page import address, alone, browser  # noqa: F401

LEADS = "told().equations.map((one) => one.lead)"


def press(page, across, up):  # noqa: F811
    box = page.locator("#plane").bounding_box()
    page.mouse.click(box["x"] + across * box["width"], box["y"] + up * box["height"])


def test_the_equations_of_a_chosen_place_follow_the_steps(page, address):  # noqa: F811
    open_lab(page, address, "curves")
    own = page.evaluate(LEADS)
    page.get_by_role("button", name="Inspect").click()
    press(page, 0.62, 0.5)
    chip = page.locator("#asked")
    expect(chip).to_contain_text("x = ")
    expect(page.locator("#math-beside")).to_have_attribute("open", "")
    name = chip.inner_text().split("\n")[0]
    page.wait_for_function(f"{LEADS}[0].includes('{name}')")
    # While somebody inspects, a click adds no point.
    assert plan(page)["added"] == []
    terms = "told().equations[0].rows.length"
    assert page.evaluate("told().step") == page.evaluate(terms) == 25
    expect(page.locator(".math-beside h3").first).to_contain_text("Posterior mean at x")
    to_part(page, 0.4)
    page.wait_for_function(f"told().step === 10 && {terms} === 10")
    # Before the first point there is nothing to ask, and after it the same place is asked again.
    to_part(page, 0)
    to_part(page, 1)
    page.wait_for_function(f"told().step === 25 && {terms} === 25")
    page.get_by_role("button", name="Back to the equations of the step").click()
    expect(chip).to_be_hidden()
    assert page.evaluate(LEADS) == own
    press(page, 0.62, 0.5)
    expect(page.locator("#clear")).to_have_text("Remove my point")


def test_a_plain_click_and_the_keyboard_ask_where_a_click_means_nothing_else(page, address):  # noqa: F811
    open_lab(page, address, "ties")
    press(page, 0.5, 0.5)
    expect(page.locator("#asked")).to_contain_text("Node ")
    first = page.evaluate(LEADS)
    page.locator("#plane").focus()
    for _ in range(25):
        page.keyboard.press("ArrowRight")
    page.keyboard.press("Enter")
    page.wait_for_function(f"{LEADS}[0] !== {first[0]!r}")
    page.keyboard.press("Escape")
    expect(page.locator("#asked")).to_be_hidden()
    # A method that cannot be asked has no key for it.
    open_lab(page, address, "zoo")
    expect(page.locator("#inspect")).to_be_hidden()


def test_another_method_forgets_the_place(page, address):  # noqa: F811
    open_lab(page, address, "nearness")
    page.keyboard.press("i")
    press(page, 0.5, 0.4)
    expect(page.locator("#asked")).to_contain_text("Point ")
    page.select_option("#method", "uphill")
    expect(page.locator("#asked")).to_be_hidden()
    expect(page.locator("#inspect")).to_have_attribute("aria-pressed", "false")


def test_on_a_phone_the_key_and_the_chosen_place_fit(page, address):  # noqa: F811
    page.set_viewport_size({"width": 412, "height": 915})
    open_lab(page, address, "unusual")
    page.get_by_role("button", name="Inspect").click()
    expect(page.locator("#asked")).to_contain_text("Click to inspect")
    press(page, 0.5, 0.4)
    expect(page.locator("#asked.open")).to_be_visible()
    for name in ("#inspect", "#asked"):
        box = page.locator(name).bounding_box()
        assert box["x"] >= 0 and box["x"] + box["width"] <= 412, name
    assert page.evaluate("document.scrollingElement.scrollWidth") <= 412


def test_a_question_goes_with_the_data_of_the_desk(page, address):  # noqa: F811
    """In the lab a page stands in a frame, and gets its rows from there."""
    rows = [[k / 4 - 2] for k in range(17)]
    given = {"names": ["x"], "rows": rows, "target": "y", "y": [x * x for [x] in rows]}
    page.goto(alone(f"{address}guide.html"))
    page.evaluate(
        """([src, given]) => { const frame = document.createElement("iframe");
        Object.assign(frame, { id: "lab", src, given: () => given });
        frame.style.cssText = "position: fixed; inset: 0; width: 1400px; height: 860px";
        document.body.append(frame); }""",
        [alone(f"{address}lab.html?page=curves"), given],
    )
    lab = page.frame_locator("#lab")
    lab.get_by_role("button", name="Inspect").click()
    with page.expect_response("**/ask_lab/curves") as told:
        lab.locator("#plane").click(position={"x": 500, "y": 300})
    assert told.value.request.post_data_json["given"] == given
    used = len(told.value.json()["math"][0]["rows"])
    expect(lab.locator("#about")).to_contain_text(f"{used} of {used}")
    assert 5 < used < 17  # some rows are held back
