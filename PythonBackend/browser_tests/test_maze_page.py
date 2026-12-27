"""The page on which agents learn to cross a maze."""

import json
from urllib.parse import unquote

import pytest
from playwright.sync_api import expect
from test_page import SEEN, address, browser  # noqa: F401


@pytest.fixture
def page(browser, address):  # noqa: F811
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    page.add_init_script(SEEN)
    problems = []
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.goto(f"{address}maze.html")
    trained(page)
    yield page
    page.close()
    assert not problems


def trained(page):
    """Waits for the numbers, stops the playback and goes to the end of the last episode."""
    page.wait_for_function(
        "!document.body.hasAttribute('aria-busy') && document.querySelector('#scores strong')"
    )
    if page.get_by_role("button", name="Pause").count():
        page.get_by_role("button", name="Pause").click()
    to_episode(page, "t.max")


def to_episode(page, frame):
    page.evaluate(
        "() => { const t = document.querySelector('#time');"
        f"t.value = {frame}; t.dispatchEvent(new Event('input')); }}"
    )


def plan(page):
    return json.loads(unquote(page.url.split("#")[1]))


def answer(page, address):  # noqa: F811
    return page.request.post(f"{address}train_agent", data=plan(page)).json()


def fact(page, name):
    return page.locator(f"#about dt:text-is('{name}') + dd").inner_text()


def number(text):
    return float(text.replace("−", "-"))


def after_change(page, act):
    before = page.url
    act()
    page.wait_for_function("(old) => location.href !== old", arg=before)
    trained(page)


def test_the_page_shows_the_numbers_of_the_training(page, address):  # noqa: F811
    result = answer(page, address)
    agent = result["agents"][0]
    expect(page.locator("#now")).to_contain_text("Episode 300")
    assert number(fact(page, "Error over all places")) == pytest.approx(
        agent["history"]["error"][-1], rel=1e-3
    )
    assert number(fact(page, "Reward")) == pytest.approx(agent["history"]["reward"][-1], rel=1e-3)
    learned, best = page.locator("#scores strong").all_inner_texts()
    assert number(learned) == pytest.approx(agent["frames"][-1]["worth"], rel=1e-3)
    assert number(best) == pytest.approx(result["best"], rel=1e-3)


def test_single_moves_can_be_followed(page, address):  # noqa: F811
    walk = answer(page, address)["agents"][0]["frames"][0]
    page.locator("#reset").click()
    page.locator("h1").click()
    length = len(walk["actions"])
    for k in range(3):
        expect(page.locator("#now")).to_have_text(f"Episode 1 · {k} of {length}")
        page.keyboard.press("ArrowRight")
    page.keyboard.press("ArrowLeft")
    expect(page.locator("#now")).to_have_text(f"Episode 1 · 2 of {length}")
    # Pointing at the start shows its four numbers as the first two moves have left them.
    start = walk["places"][0]
    learned = walk["table"][start][:]
    for place, action, value in zip(
        walk["places"][:2], walk["actions"][:2], walk["values"][:2], strict=True
    ):
        if place == start:
            learned[action] = value
    assert any(learned)
    row, column = divmod(start, 11)
    page.get_by_role("button", name=f"Row {row + 1}, column {column + 1}: start").hover()
    shown = page.locator("#place td:nth-child(2)").all_inner_texts()
    assert [number(text) for text in shown] == pytest.approx(learned, rel=1e-3)


def test_walls_can_be_put_and_removed(page):
    place = page.get_by_role("button", name="Row 10, column 1: free")
    after_change(page, place.click)
    assert plan(page)["changed"] == [99]
    expect(page.get_by_role("button", name="Row 10, column 1: wall")).to_be_visible()
    page.reload()
    trained(page)
    expect(page.locator("#undo")).to_have_text("Undo 1 change")
    # The keyboard reaches every place as well.
    page.locator("[data-cell='110']").focus()
    page.keyboard.press("ArrowRight")
    after_change(page, lambda: page.keyboard.press("Enter"))
    expect(page.locator("#say")).to_have_text("The goal is walled off.")
    after_change(page, page.locator("#undo").click)
    assert plan(page)["changed"] == []


def test_a_click_in_the_picture_changes_a_place_and_a_drag_does_not(page):
    # Without movement the map is there at once.
    page.emulate_media(reduced_motion="reduce")
    page.reload()
    trained(page)
    page.locator("label", has_text="Map").click()
    box = page.locator("#surface").bounding_box()
    x, y = box["x"] + box["width"] / 2 - 80, box["y"] + box["height"] / 2 + 60
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 60, y, steps=4)
    page.mouse.up()
    expect(page.locator("#undo")).to_be_hidden()
    assert plan(page)["changed"] == []
    after_change(page, lambda: page.mouse.click(x, y))
    assert len(plan(page)["changed"]) == 1


@pytest.mark.parametrize(
    ("example", "says"),
    [
        ("The cliff: Q-learning, SARSA", "No way from the start is better"),
        ("No exploration gets stuck", "content with the small prize"),
        ("Great expectations", "No way from the start is better"),
        ("Slippery floor", "0.108 less than the best one"),
        ("Backwards through a maze", "No way from the start is better"),
        ("Believing only the last try", "3.09 less than the best one"),
    ],
)
def test_the_examples_show_what_they_say(page, address, example, says):  # noqa: F811
    after_change(page, lambda: page.get_by_label("Examples").select_option(label=example))
    expect(page.locator("#say")).to_contain_text(says)
    result = answer(page, address)
    start, first = result["maze"]["start"], result["agents"][0]
    if example.startswith("The cliff"):
        quick, careful = (sum(a["history"]["reward"]) for a in result["agents"])
        assert careful > quick
        page.locator("#whose label", has_text="SARSA").click()
        expect(page.locator("#say")).to_have_text(
            "It has found a way to the goal with 17 moves. The shortest has 13."
        )
    if example == "Slippery floor":
        assert max(range(4), key=result["truth"][start].__getitem__) == 3
        assert max(range(4), key=first["frames"][-1]["table"][start].__getitem__) == 3
    if example.startswith("Believing"):
        calm = page.request.post(f"{address}train_agent", data=plan(page) | {"rate": 0.1}).json()
        gap = result["best"] - calm["agents"][0]["frames"][-1]["worth"]
        assert gap < 0.3
    for tab in ("Moves", "Error of the values", "Learned way"):
        page.get_by_role("tab", name=tab).click()
        assert page.locator("[role=tabpanel]:visible svg path").count() >= len(result["agents"])
    expect(page.locator("#message")).to_be_empty()


def test_true_values_and_errors_can_be_shown(page):
    page.locator("label", has_text="Error").click()
    expect(page.locator("#scale-name")).to_have_text("error")
    expect(page.locator("#lowest")).to_have_text("0")
    page.locator("label", has_text="True").click()
    expect(page.locator("#scale-name")).to_have_text("value")


def test_too_much_work_is_explained(page):
    for name in ("SARSA", "Expected SARSA"):
        page.get_by_label(name, exact=True).check()
    for name in ("Episodes", "Moves at most"):
        page.get_by_label(name, exact=True).fill("1000")
        page.keyboard.press("Enter")
    expect(page.locator("#message")).to_contain_text("too long")


def test_small_screens_do_not_scroll_sideways(browser, address):  # noqa: F811
    page = browser.new_page(viewport={"width": 390, "height": 800})
    page.add_init_script(SEEN)
    page.goto(f"{address}maze.html")
    trained(page)
    assert page.evaluate("document.documentElement.scrollWidth") <= 390
    assert page.locator("#surface").bounding_box()["height"] > 250
    page.close()
