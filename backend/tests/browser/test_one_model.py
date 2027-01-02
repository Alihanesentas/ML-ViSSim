"""The model of the lab inside the simulations, and the screens of a desk when an example comes."""

import json

import numpy as np
import pytest
from playwright.sync_api import expect
from test_one_context import QUIET, settle
from test_page import SEEN, address, browser  # noqa: F401

LINES, CLASSES = ["curves", "twice", "formula"], ["borders", "network", "asking"]
ALONE = ["clusters", "unusual", "making"]
# Every canvas notes what is drawn on it: the dots with their colours, and the dashed line of the
# model of the lab. So a test sees what a person sees, whatever the page calls it.
SPY = """(() => {
    const own = CanvasRenderingContext2D.prototype, drawn = window.drawn = { dots: [], lines: [] };
    let path = [], dot = null;
    const hear = (name, note) => {
        const was = own[name];
        own[name] = function (...all) { note.call(this, ...all); return was.apply(this, all); };
    };
    hear("beginPath", () => { path = []; dot = null; });
    hear("moveTo", (x, y) => { path.push([x, y, 0]); });
    hear("lineTo", (x, y) => { path.push([x, y, 1]); });
    hear("arc", (x, y) => { dot = [x, y]; });
    hear("fill", function () {
        if (dot) drawn.dots.push({ on: this.canvas.id, at: dot, color: this.fillStyle });
    });
    hear("stroke", function () {
        const dash = this.getLineDash().join();
        if (dash === "9,6") drawn.lines.push({ on: this.canvas.id, path });
    });
})();"""
CURVE = {
    "formula": "a*sin(b*x) + c*x",
    "weights": {"a": 3, "b": 2, "c": 0.37},
    "data": {"formula": "3 sin(2 x) + 0.37 x", "features": 1, "rows": 120, "noise": 0, "seed": 4},
}
BORDER = {
    "formula": "w0 + w1*x1 + w2*x2",
    "loss": "softplus(p) - y*p",
    "weights": {"w0": -2, "w1": 8, "w2": 4},
    "data": {
        "formula": "max(0, sign(2 x1 + x2 - 0.5))",
        "features": 2,
        "rows": 200,
        "noise": 0,
        "seed": 4,
    },
}


CHANGED = """(change) => page.restore({
    table: null, full: { ...page.state.plan, ...change } })"""


@pytest.fixture(scope="module")
def lab(browser, address):  # noqa: F811
    page, problems = browser.new_page(viewport={"width": 1440, "height": 900}), []
    page.add_init_script(SEEN)
    page.add_init_script(SPY)
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.goto(f"{address}playground.html?example=3")
    settle(page)
    yield page
    page.close()
    assert not problems


def put(page, plan, screens):
    """This model on these data, and these screens."""
    page.evaluate(
        """([plan, screens]) => {
            const { data, ...model } = plan, old = page.state.plan, walkers = [
                { algorithm: "GradientDescent", settings: { learning_rate: 0.01 } }];
            desk.layout = { row: screens };
            page.restore({ table: null, full: { ...old, equations: [], law: null, fixed: [],
                axes: null, l1: 0, l2: 0, turn: null, steps: 20, loss: "(p - y)^2 / 2", walkers,
                ...model, data: { ...old.data, validation: 0, columns: null, ...data } } });
        }""",
        [plan, screens],
    )
    settle(page)


def frame_of(page, name):
    return page.locator(f"[data-screen={name}] iframe").element_handle().content_frame()


def drawn(page, name, step, again=True):
    """What the simulation draws with the model of the lab at this step.

    With `again` it is told to draw once more. Without, it has to have heard of the step itself.
    """
    frame, clean = frame_of(page, name), "() => { drawn.dots = []; drawn.lines = []; }"
    page.evaluate("page.go(page.state.result.last)")
    page.wait_for_timeout(150)
    frame.evaluate(clean)
    page.evaluate("(step) => page.go(step)", step)
    page.wait_for_timeout(250)
    if again:
        # A model that is exact from the beginning has no other step to come from.
        frame.evaluate(f"() => {{ ({clean})(); dispatchEvent(new Event('mine')); }}")
    found = frame.evaluate("drawn")
    assert found["lines"], "the model of the lab is not in the picture"
    return found


@pytest.mark.parametrize("name", LINES)
def test_the_dashed_line_goes_through_rows_without_noise(lab, name):
    """The model is the rule behind the rows, so its line has to meet every one of their dots."""
    put(lab, CURVE, ["features", name])
    found = drawn(lab, name, 0)
    line = np.array([place[:2] for place in found["lines"][-1]["path"]])
    dots = np.array([one["at"] for one in found["dots"]])
    # The tree of a formula stands beside the curve.
    dots = dots[(dots[:, 0] >= line[0, 0] - 1) & (dots[:, 0] <= line[-1, 0] + 1)]
    off = np.abs(np.interp(dots[:, 0], line[:, 0], line[:, 1]) - dots[:, 1])
    assert len(dots) > 20 and np.mean(off < 0.6) > 0.95
    assert np.ptp(line[:, 1]) > 60 and np.ptp(line[:, 0]) > 150


@pytest.mark.parametrize("name", CLASSES)
def test_the_dashed_line_parts_the_classes(lab, name):
    put(lab, BORDER, ["features", name])
    lab.evaluate("desk.dock.enlarge(desk.open.find(({ kind }) => kind.whole).id)")
    lab.wait_for_timeout(600)
    found = drawn(lab, name, 0)
    canvas = "answer" if name == "network" else "plane"
    line = np.array([p[:2] for p in [o for o in found["lines"] if o["on"] == canvas][-1]["path"]])
    (x0, y0), (x1, y1) = line[0], line[-1]
    assert np.hypot(x1 - x0, y1 - y0) > 60
    sides = {}
    for dot in found["dots"]:
        if dot["on"] == canvas:
            x, y = dot["at"]
            side = (x1 - x0) * (y - y0) - (y1 - y0) * (x - x0) > 0
            sides.setdefault(dot["color"], []).append(side)
    pure = {color: some[0] for color, some in sides.items() if len(some) > 4 and len({*some}) == 1}
    # Unlabelled points lie on both sides. Every colour of a class lies on one.
    assert {*pure.values()} == {False, True}, {k: np.mean(v) for k, v in sides.items()}


@pytest.mark.parametrize("name", LINES + CLASSES)
def test_a_simulation_follows_the_model_the_cost_and_the_step(lab, name):
    """No other question is asked for it: the line is calculated in the page."""
    curve = name in LINES
    put(lab, CURVE if curve else BORDER, ["features", name])
    first = drawn(lab, name, 0)["lines"][-1]["path"]
    asked = []
    hear = lambda one: one.method == "POST" and asked.append(one)  # noqa: E731
    lab.on("request", hear)
    changes = (
        [{"formula": "a*sin(b*x) + c*x^2"}, {"weights": {"a": 1, "b": 1, "c": 0}}]
        if curve
        else [{"formula": "w0 + w1*x1 + w2*x2 + x1^2"}, {"weights": {"w0": 2, "w1": 1, "w2": 3}}]
    )
    for change in changes:
        lab.evaluate(
            CHANGED,
            change,
        )
        settle(lab)
        assert drawn(lab, name, 0)["lines"][-1]["path"] != first
    lab.remove_listener("request", hear)
    assert not [one for one in asked if '"given"' in (one.post_data or "")]
    # The weights are not at their minimum now. Another cost leads them along another way. Both
    # formulas are equally high, so the picture keeps its size.
    ways = {}
    for loss in ["(p - y)^2 / 2", "(p - y)^2 / 8"]:
        lab.evaluate(
            """(loss) => page.restore({ table: null, full: { ...page.state.plan, loss } })""", loss
        )
        settle(lab)
        assert lab.evaluate("page.state.result.last") > 5
        ways[loss] = [drawn(lab, name, step, False)["lines"][-1]["path"] for step in (0, 5)]
    (start, moved), (again, other) = ways.values()
    assert start == again
    assert moved != start and other != moved


@pytest.mark.parametrize("name", ALONE)
def test_a_method_without_y_says_that_the_model_has_no_part_in_it(lab, name):
    put(lab, BORDER, ["features", name])
    screen = lab.locator(f"[data-screen={name}]")
    expect(screen.locator(".uses")).to_have_text("data only")
    block = screen.frame_locator("iframe").locator("#from-lab")
    assert "Your model and your cost have no part in it" in block.text_content()
    frame = frame_of(lab, name)
    frame.evaluate("() => { drawn.lines = []; }")
    lab.evaluate("page.go(3)")
    lab.wait_for_timeout(250)
    assert not frame.evaluate("drawn.lines")


def test_a_simulation_says_what_it_has_from_the_lab(lab):
    put(lab, BORDER, ["features", "curves"])
    lab.evaluate("page.go(5)")
    screen = lab.locator("[data-screen=curves]")
    expect(screen.locator(".uses")).to_have_text("data, model, cost")
    expect(screen.locator(".said")).to_contain_text("dashed: your model, step 5")
    lines = dict(
        frame_of(lab, "curves").evaluate("""() => [...document.querySelectorAll("#from-lab dt")]
            .map((one) => [one.textContent, one.nextElementSibling.textContent])""")
    )
    row = lab.evaluate("desk.board.row") + 1
    cost = lab.evaluate("page.state.result.runs[0].cost[5]")
    assert lines["Data"].startswith("y by x1") and lines["Others"] == f"fixed at row {row}"
    assert (lines["Model"], lines["Cost"]) == (BORDER["formula"], BORDER["loss"])
    assert lines["Step"].startswith("5 of 20, C = ")
    assert float(lines["Step"].split("= ")[1]) == pytest.approx(cost, rel=5e-3)
    expect(lab.locator("#bearer")).to_contain_text("Regression and uncertainty")


LAYOUT = "desk.layout"


def names(page):
    return page.evaluate("desk.open.filter(({ aside }) => !aside).map(({ kind }) => kind.name)")


@pytest.fixture
def desk(browser, address):  # noqa: F811
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    page.add_init_script(SEEN)
    page.goto(f"{address}playground.html?example=3")
    page.wait_for_function(QUIET, timeout=60_000)
    settle(page)
    yield page
    page.close()


def test_an_example_lays_out_a_desk_that_nobody_has_touched(desk):
    before = desk.evaluate(LAYOUT)
    desk.select_option("#example", "1")
    settle(desk)
    assert names(desk) == ["training", "features", "ready"]
    expect(desk.locator("#its-screens")).to_have_count(0)
    desk.select_option("#example", label="Damped spring")
    settle(desk)
    assert names(desk) == ["features", "equation", "maths"]
    desk.select_option("#example", "3")
    settle(desk)
    desk.select_option("#example", "1")
    settle(desk)
    # Undo brings the screens of before with the model of before.
    desk.get_by_role("button", name="Undo:").first.click()
    settle(desk)
    assert desk.evaluate(LAYOUT) == before
    assert desk.evaluate("page.state.plan.formula") == "a * exp(-b * x) * sin(c * x + d)"


@pytest.mark.parametrize("touch", ["add", "close", "move", "settings"])
def test_an_example_leaves_the_screens_of_somebody_where_they_are(desk, touch):
    desk.evaluate(
        {
            "add": "() => { desk.add('curves'); }",
            "close": "desk.close(desk.open.find(({ kind }) => kind.name === 'maths'))",
            "move": """desk.dock.shift(
                desk.open.find(({ kind }) => kind.name === 'training').id, 'left')""",
            "settings": "() => { desk.layout = { row: [['ready', { kind: 'forest' }], 'loss'] }; }",
        }[touch]
    )
    settle(desk)
    mine = desk.evaluate(LAYOUT)
    for example in ("1", "7", "3", "1"):
        desk.select_option("#example", example)
        settle(desk)
        assert desk.evaluate(LAYOUT) == mine
    # Those of the example are one click away, and Undo brings back both the model and the screens.
    desk.locator("#its-screens").click()
    settle(desk)
    assert names(desk) == ["training", "features", "ready"]
    desk.get_by_role("button", name="Undo:").first.click()
    settle(desk)
    assert desk.evaluate(LAYOUT) == mine
    assert desk.evaluate("page.state.plan.formula") == "a * exp(-b * x) * sin(c * x + d)"


def test_an_example_opened_inside_a_simulation_changes_the_lab_and_the_simulation(desk):
    desk.evaluate("() => { desk.dock.enlarge(desk.add('curves').id); }")
    settle(desk)
    screens, full = desk.evaluate(LAYOUT), desk.evaluate("desk.dock.full")
    block = desk.frame_locator("[data-screen=curves] iframe").locator("#from-lab")
    expect(block.locator("select")).to_have_value("Damped oscillation")
    heard = []
    desk.on("request", lambda one: one.method == "POST" and heard.append(one))
    block.locator("select").select_option("Fourier series")
    settle(desk)
    assert desk.evaluate("desk.dock.full") == full and desk.evaluate(LAYOUT) == screens
    assert "b[k]*sin(k*x)" in block.text_content()
    given = [json.loads(one.post_data).get("given") for one in heard if "run_lab" in one.url]
    assert given[-1]["rows"][0][0] == desk.evaluate("desk.board.table.columns.x[0]")
    assert (
        desk.input_value("#example", timeout=2000)
        if desk.locator("#example").is_visible()
        else desk.evaluate("document.getElementById('example').value") == "8"
    )
