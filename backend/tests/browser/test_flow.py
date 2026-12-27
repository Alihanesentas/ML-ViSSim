"""The lights that follow the best moves from every place of the maze."""

import re

from playwright.sync_api import expect
from test_maze_page import page  # noqa: F401
from test_page import address, browser  # noqa: F401


def counts(page):  # noqa: F811
    lines = page.locator("#fates span").all_inner_texts()
    return {re.sub(r"^\d+ ", "", line): int(line.split()[0]) for line in lines}


def test_every_way_is_followed_to_its_end(page):  # noqa: F811
    """Three to the goal, two in a circle, one that leads into it and one without advice."""
    found = page.evaluate(
        """async () => {
            const { waysOf } = await import(new URL("js/maze/flow.js", location.href).href);
            const cells = [0, 0, 0, 2, 0, 0, 0, 0], next = [1, 2, 3, null, 5, 4, 4, null];
            return waysOf(cells, [2, 0, 1, 4, 5, 6, 7], (cell) => next[cell], 0);
        }"""
    )
    assert [way["end"] for way in found] == [2, 2, 2, "circle", "circle", "circle", "unknown"]
    assert [way["moves"] for way in found[:3]] == [1, 3, 2]


def test_the_true_moves_lead_everybody_to_the_goal(page):  # noqa: F811
    page.locator("label:has(#flow)").click()
    page.locator("label", has_text="True").click()
    page.wait_for_timeout(300)
    found, places = counts(page), int(page.locator("#fates strong").inner_text().split()[2])
    assert found.pop("reach the goal") == places and not any(found.values())


def comes_to_rest(canvas):
    """Wait until the same picture is seen three times in a row. A slow machine takes its time."""
    seen = []
    for _ in range(50):
        seen.append(canvas.screenshot())
        if len(seen) > 2 and seen[-1] == seen[-2] == seen[-3]:
            return
        canvas.page.wait_for_timeout(300)
    raise AssertionError("Something still moves")


def test_the_lights_move_and_go_again(page):  # noqa: F811
    canvas = page.locator("#surface")
    comes_to_rest(canvas)
    page.locator("label:has(#flow)").click()
    page.wait_for_timeout(500)
    one = canvas.screenshot()
    page.wait_for_timeout(300)
    assert canvas.screenshot() != one
    # At the start of the training nobody knows a way.
    page.locator("#reset").click()
    page.wait_for_timeout(300)
    assert counts(page)["reach the goal"] == 0
    page.locator("label:has(#flow)").click()
    expect(page.locator("#fates")).to_be_hidden()
    comes_to_rest(canvas)
