"""Videos of a network that learns, of the sheet that it folds, and of an agent in a maze."""

import pytest
from playwright.sync_api import expect
from test_film import saved
from test_maze_page import trained as walked
from test_network_page import trained
from test_page import SEEN, address, browser  # noqa: F401


@pytest.mark.parametrize(
    ("path", "view", "shown"),
    [
        ("network.html", "Neurons", "#net"),
        ("network.html", "Folding", "#folds"),
        ("network.html", "Loss surface", "#surface"),
        ("maze.html", "3D", "#surface"),
    ],
)
def test_every_view_can_be_filmed(browser, address, path, view, shown):  # noqa: F811
    page = browser.new_page(viewport={"width": 1100, "height": 760})
    page.add_init_script(SEEN)
    problems = []
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.goto(f"{address}{path}")
    (walked if path == "maze.html" else trained)(page)
    if path == "maze.html":
        page.select_option("#speed", "episodes")
    page.locator("#view label", has_text=view).first.click()
    button = page.locator("#film")
    _, video = saved(page, button.click)
    stage = page.locator(shown).bounding_box()
    assert video["size"] == pytest.approx([stage["width"], stage["height"]], abs=2)
    assert video["seconds"] > 2
    first, last = video["pictures"]
    assert first["colors"] > 200 and last["colors"] > 200
    changed = first["image"] != last["image"]
    assert changed
    expect(button).to_have_text("Save video")
    expect(page.locator("#message")).to_contain_text("ml-vissim.")
    page.close()
    assert not problems


def test_another_view_ends_the_film(browser, address):  # noqa: F811
    page = browser.new_page()  # noqa: F811
    page.add_init_script(SEEN)
    page.goto(f"{address}network.html")
    trained(page)

    def film():
        page.locator("#film").click()
        page.wait_for_timeout(700)
        page.locator("#view label", has_text="Folding").click()

    _, video = saved(page, film)
    assert 0.3 < video["seconds"] < 20
    page.close()
