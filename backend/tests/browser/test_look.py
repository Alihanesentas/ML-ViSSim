"""The dark look is the usual one. A button changes to the light one, and the choice stays."""

import pytest
from playwright.sync_api import expect
from test_page import SEEN, address, browser  # noqa: F401

BACKGROUND = "getComputedStyle(document.body).backgroundColor"
# How light a drawing is: the middle one of all its dots, on the ground it stands on.
LIGHT = """(name) => {
  const canvas = document.querySelector(name), copy = new OffscreenCanvas(200, 120);
  const pen = copy.getContext("2d");
  pen.fillStyle = getComputedStyle(document.querySelector("#stage")).backgroundColor;
  pen.fillRect(0, 0, 200, 120);
  pen.drawImage(canvas, 0, 0, 200, 120);
  const { data } = pen.getImageData(0, 0, 200, 120), all = [];
  for (let i = 0; i < data.length; i += 4) all.push((data[i] + data[i + 1] + data[i + 2]) / 3);
  return all.sort((a, b) => a - b)[all.length / 2];
}"""


def lightness(colour):
    return sum(map(float, colour[4:-1].split(",")[:3])) / 3


@pytest.mark.parametrize(
    ("place", "picture"),
    [
        ("", None),
        ("lab.html?page=asking", "#plane"),
        ("borders.html", "#plane"),
        ("simulations.html", None),
    ],
)
def test_a_button_changes_the_look_and_the_choice_stays(browser, address, place, picture):  # noqa: F811
    context = browser.new_context(viewport={"width": 1400, "height": 850}, color_scheme="light")
    page = context.new_page()
    page.add_init_script(SEEN)
    errors = []
    page.on("pageerror", errors.append)
    page.goto(f"{address}{place}")
    button = page.get_by_role("button", name="Light theme")
    expect(button).to_have_attribute("aria-pressed", "false")
    assert lightness(page.evaluate(BACKGROUND)) < 40
    page.wait_for_function("!document.body.hasAttribute('aria-busy')")
    button.click()
    expect(button).to_have_attribute("aria-pressed", "true")
    assert lightness(page.evaluate(BACKGROUND)) > 200
    if picture:
        assert page.evaluate(LIGHT, picture) > 150
    page.goto(f"{address}maze.html")
    assert lightness(page.evaluate(BACKGROUND)) > 200
    page.get_by_role("button", name="Light theme").click()
    assert lightness(page.evaluate(BACKGROUND)) < 40
    page.reload()
    assert lightness(page.evaluate(BACKGROUND)) < 40
    assert not errors
    context.close()
