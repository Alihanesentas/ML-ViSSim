"""Where a ball of the lab lies, and how it is joined to the surface when it does not lie on it."""

import pytest
from test_one_context import settle
from test_page import SEEN, address, browser  # noqa: F401

# A line joins the two from this many radii on.
APART = 1.5
# BALL with its rim, in js/surface/scene.js.
RADIUS = 0.021 * 1.12
TRAINING = "desk.open.find(({ kind }) => kind.name === 'training')"
# Every step of the first walk: how far its ball is from the ground that is drawn, in radii, and the
# lower and the upper end of the line between them.
WALK = """() => {
    const { scene } = desk.open.find(({ kind }) => kind.name === "training").screen, found = [];
    for (let step = 0; step <= page.state.result.last; step++) {
        scene.setTime(step);
        const [{ ball, stem, off }] = scene.walkers, [rod, foot] = stem.children;
        const half = rod.scale.y / 2;
        found.push({ step, seen: ball.visible, off, stem: stem.visible,
            ball: ball.position.toArray(), foot: foot.position.toArray(),
            ends: [rod.position.y - half, rod.position.y + half] });
    }
    return found;
}"""
GROUPS = """() => [...document.querySelectorAll("[data-screen=maths] *")]
    .filter((one) => !one.children.length).map((one) => one.textContent.trim()).filter(Boolean)"""


@pytest.fixture(scope="module")
def page(browser, address):  # noqa: F811
    page, problems = browser.new_page(viewport={"width": 1200, "height": 800}), []
    page.add_init_script(SEEN)
    page.on("pageerror", lambda error: problems.append(str(error)))
    yield page
    page.close()
    assert not problems


def shown(page, address, example):  # noqa: F811
    page.goto(f"{address}playground.html{example}")
    settle(page)
    page.evaluate("() => { desk.layout = { row: ['training', 'maths'] }; }")
    settle(page)
    page.wait_for_function(f"{TRAINING}.screen?.scene.walkers?.length")
    return page.evaluate(WALK)


def test_a_line_joins_a_ball_with_its_place_on_the_surface(page, address):  # noqa: F811
    """97 weights do not fit into a picture with two. The ball has the cost of all of them."""
    walk = [one for one in shown(page, address, "") if one["seen"]]
    apart = [one for one in walk if abs(one["off"]) > APART]
    assert len(apart) > 20
    for one in walk:
        assert one["stem"] == (abs(one["off"]) > APART), one["step"]
    for one in apart:
        # The ball lies on its cost, so the line ends at its lowest point and not in its middle.
        low, high = sorted([one["ball"][1] - RADIUS, one["foot"][1]])
        assert one["ends"] == pytest.approx([low, high], abs=1e-6)
        assert one["foot"][0] == one["ball"][0] and one["foot"][2] == one["ball"][2]
    # The plane goes through the last weights, so there the two are one.
    assert abs(walk[-1]["off"]) < 0.5 and not walk[-1]["stem"]


def test_the_screen_and_math_say_why_they_are_apart(page, address):  # noqa: F811
    shown(page, address, "")
    page.evaluate("page.go(0)")
    page.wait_for_timeout(300)
    said = page.evaluate(f"{TRAINING}.said.textContent")
    assert "the line joins them" in said
    words = page.evaluate(GROUPS)
    assert "all 97 weights (ball)" in words and "their part in the plane (surface)" in words
    cost = page.evaluate("page.state.result.runs[0].cost[0]")
    assert float(words[words.index("all 97 weights (ball)") + 1]) == pytest.approx(cost, rel=1e-3)
    page.evaluate("page.go(page.state.result.last)")
    page.wait_for_timeout(300)
    assert "of the trajectory" in page.evaluate(f"{TRAINING}.said.textContent")


def test_over_two_weights_every_ball_lies_on_the_surface(page, address):  # noqa: F811
    walk = [one for one in shown(page, address, "?example=1") if one["seen"]]
    count = page.evaluate("page.state.result.runs[0].names?.length ?? 2")
    assert count == 2 and len(walk) > 20
    assert max(abs(one["off"]) for one in walk) < APART
    assert not any(one["stem"] for one in walk)
