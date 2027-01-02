"""The slide "Classification" trains its network in the page. Here the backend does the same."""

import json
import math
import re

import numpy as np
import pytest
from playwright.sync_api import expect
from test_intro_page import DRAWN, go, open_at  # noqa: F401
from test_page import address, browser  # noqa: F401

from models.own_activation import activation_of
from services.data.plane_data import Points
from services.networks.training_service import Net, Plan, walk
from tests.unit import record_slides as record

SLIDE, PART, REACH = ".slide[data-show=network]", 2, 1.45
KEPT = json.loads((record.FOLDER / "network.json").read_text("utf-8"))
TRAIN = """async ([shape, sizes, rate, penalty, goal]) => {
    const { begin, first, Net, Run } = await import("/js/intro/live/network.js");
    const get = async (name) => (await fetch(`/assets/intro/${name}.json`)).json();
    const { x, y, batch } = (await get("network"))[shape], draws = await get("draws");
    const raw = Uint8Array.from(atob(draws.normals), (one) => one.charCodeAt(0));
    draws.normals = new Float64Array(raw.buffer);
    const points = { x: Float64Array.from(x.flat()), y: Uint8Array.from(y) };
    const net = new Net(sizes), start = begin(net, draws), plan = { sizes, rate, penalty, batch };
    const rows = y.map((_, k) => k), slope = new Float64Array(net.count);
    net.slope(start.w, points, rows, 0, rows.length, slope);
    const run = new Run({ plan, points, fresh: points, states: [first(start)], goal });
    run.grow();
    const { states, gone, scores } = run;
    return { slope: [...slope], path: states.map(({ w }) => [...w]), gone, scores };
}"""


@pytest.fixture
def small(browser, address):  # noqa: F811
    """A page that only calculates, without the introduction around it."""
    page = browser.new_page()
    page.goto(f"{address}assets/intro/sine.json")
    yield page
    page.close()


@pytest.mark.parametrize(
    ("shape", "layers", "rate", "penalty", "epochs"),
    [
        ("spirals", (16, 16), 0.01, 0.0, 30),
        ("circles", (3,), 0.3, 0.01, 30),
        ("squares", (5, 5), 0.05, 0.003, 30),
        ("spirals", (2, 2), 1e9, 0.0, 10),
    ],
)
def test_the_page_trains_as_the_backend_does(small, shape, layers, rate, penalty, epochs):
    """The slopes by backpropagation, and every weight after every epoch of ten steps."""
    kept = KEPT[shape]
    seen = Points(np.array(kept["x"]), np.array(kept["y"], float))
    plan = Plan(layers=layers, rate=rate, penalty=penalty, epochs=epochs)
    net = Net(layers, activation_of("tanh"))
    path, ended = walk(net, plan, seen)
    found = small.evaluate(TRAIN, [shape, [2, *layers, 1], rate, penalty, epochs])
    np.testing.assert_allclose(found["path"][0], path[0], rtol=1e-12)
    np.testing.assert_allclose(found["slope"], net.slope(path[0], seen.x, seen.y), atol=1e-12)
    assert found["gone"] == (ended == "diverged") == (rate > 1e6)
    assert len(found["path"]) == len(path)
    np.testing.assert_allclose(found["path"], path, rtol=1e-6, atol=1e-7)
    for epoch, loss in zip(found["scores"]["epochs"], found["scores"]["loss"], strict=True):
        assert loss == pytest.approx(float(net.loss(path[epoch], seen)), rel=1e-6)


@pytest.mark.parametrize("shape", KEPT)
def test_the_page_finds_the_recorded_run_again(small, shape):
    kept = KEPT[shape]
    asked = [shape, kept["sizes"], kept["rate"], 0, kept["epochs"][-1]]
    found = small.evaluate(TRAIN, asked)
    path = np.frombuffer(record.b64decode(kept["path"]["values"]), "<i2") / 32767
    path = path.reshape(len(kept["epochs"]), -1) * kept["path"]["most"]
    np.testing.assert_allclose(np.array(found["path"])[kept["epochs"]], path, atol=2e-3)
    np.testing.assert_allclose(found["scores"]["loss"], kept["loss"], atol=1e-3)


# ---- What a hand does


@pytest.fixture(autouse=True)
def patient():
    """Without a graphics chip the first slide of the introduction needs long to start."""
    expect.set_options(timeout=30_000)
    yield
    expect.set_options(timeout=5_000)


def ready(open_at, size="desk"):  # noqa: F811
    page = open_at(size)
    go(page, PART)
    expect(page.locator(f"{SLIDE} .line")).to_have_count(5)
    expect(page.locator("#told")).to_have_text("Epoch 300, 98.6 % right")
    # Behind it, the page calculates the recorded run again.
    page.locator(f"{SLIDE}[data-trained]").wait_for()
    return page


def place(page, x, y):
    """Where a pair of numbers of the picture lies in the window."""
    box, phone = page.locator(f"{SLIDE} .picture").bounding_box(), page.viewport_size["width"] < 500
    left, right = box["x"] + (38 if phone else 52), box["x"] + box["width"] - (16 if phone else 28)
    above = box["y"] + (78 if phone else 50) + 6
    below = box["y"] + box["height"] - (28 if phone else 36)
    scale = min(right - left, below - above) / 2 / REACH
    return (left + right) / 2 + x * scale, (above + below) / 2 - y * scale


def free():
    """The place inside the spirals that is farthest from every point."""
    line = np.linspace(-1, 1, 81)
    places = np.stack(np.meshgrid(line, line), axis=-1).reshape(-1, 2)
    points = np.array(KEPT["spirals"]["x"])
    return places[np.linalg.norm(places[:, None] - points, axis=2).min(axis=1).argmax()].tolist()


def epoch(page) -> int:
    return int(re.search(r"Epoch (\d+)", page.locator("#told").inner_text())[1])


@pytest.mark.parametrize("size", ["desk", "phone"])
def test_a_new_point_lets_the_training_go_on(open_at, size):  # noqa: F811
    page = ready(open_at, size)
    spot = place(page, *free())
    (page.touchscreen.tap if size == "phone" else page.mouse.click)(*spot)
    expect(page.locator("#told")).to_contain_text("Epoch 420", timeout=10_000)
    expect(page.locator(f"{SLIDE} [data-key=L] small")).to_contain_text("301 points")
    # The training loss, that of new points, and the run before the change
    expect(page.locator(f"{SLIDE} .trace svg path[stroke-dasharray]")).not_to_have_count(0)
    page.get_by_role("button", name="Undo").click()
    expect(page.locator("#told")).to_have_text("Epoch 300, 98.6 % right")
    expect(page.locator(f"{SLIDE} [data-key=L] small")).to_contain_text("300 points")


def test_the_network_follows_a_point_that_is_dragged(open_at):  # noqa: F811
    page = ready(open_at)
    points = np.array(KEPT["spirals"]["x"])
    apart = np.linalg.norm(points[:, None] - points, axis=2) + 9 * np.eye(len(points))
    alone = int(apart.min(axis=1).argmax())
    x, y = place(page, *points[alone])
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(*place(page, 0.2, 1.3), steps=12)
    page.wait_for_timeout(600)
    # It learns while the hand still holds the point.
    assert epoch(page) > 300
    page.mouse.up()
    expect(page.locator(f"{SLIDE} [data-key^='1:'] small")).to_contain_text("· 0.2 ")
    # Out of the picture, and the point is gone.
    page.wait_for_timeout(400)
    page.mouse.move(*place(page, 0.2, 1.3))
    page.mouse.down()
    page.mouse.move(*place(page, 0.2, 2.1), steps=8)
    page.mouse.up()
    expect(page.locator(f"{SLIDE} [data-key=L] small")).to_contain_text("299 points")
    page.get_by_role("button", name="Start over").click()
    expect(page.locator("#told")).to_have_text("Epoch 300, 98.6 % right")


def typed(page, label, value):
    field = page.locator(SLIDE).get_by_role("spinbutton", name=label)
    field.fill(str(value))
    field.press("Enter")


def test_runs_that_fail_say_so(open_at):  # noqa: F811
    page = ready(open_at)
    told = page.locator("#told")
    typed(page, "Neurons per layer", 1)
    expect(told).to_contain_text("the loss no longer falls", timeout=10_000)
    assert epoch(page) == 300 and "6" == told.inner_text().split(", ")[1][0]
    typed(page, "Neurons per layer", 16)
    typed(page, "Learning rate η", 1)
    expect(told).to_contain_text("Epoch 300", timeout=10_000)
    expect(told).to_contain_text("loss above that of epoch")


def test_the_calculation_follows_the_point_through_the_network(open_at):  # noqa: F811
    page = ready(open_at)
    lines = page.locator(f"{SLIDE} .line").all_inner_texts()
    _first, _second, z, p, loss = (number(one.split("\n")[1]) for one in lines)
    for one in lines[:2]:
        _text, value, numbers = one.split("\n")
        assert worked(numbers) == pytest.approx(number(value), abs=0.02)
    assert worked(lines[2].split("\n")[2]) == pytest.approx(z, abs=0.05)
    assert p == pytest.approx(1 / (1 + math.exp(-z)), rel=1e-2)
    orange = "1 − p" not in lines[4]
    assert loss == pytest.approx(-math.log(p if orange else 1 - p), rel=2e-2)


def number(text) -> float:
    text = text.strip().replace("−", "-")
    small = re.fullmatch(r"(?:(-?[\d.]+)×)?10([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)", text)
    if not small:
        return float(text)
    power = small[2].translate(str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "-0123456789"))
    return float(small[1] or 1) * 10 ** int(power)


def worked(numbers) -> float:
    """What the numbers under a formula give, such as `tanh(1.2 · 0.5 − 3 from 15 more + 0.1)`."""
    plain = re.sub(r" from \d+ more", "", numbers).replace("·", "*").replace("−", "-")
    plain = re.sub(r"[\d.]+×10[⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+|10[⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+", lambda m: str(number(m[0])), plain)
    return eval(plain, {"tanh": math.tanh, "__builtins__": {}})  # noqa: S307


def test_a_line_of_a_neuron_shows_its_own_answer(open_at):  # noqa: F811
    page = ready(open_at)
    whole = page.evaluate(DRAWN, PART)
    page.locator(f"{SLIDE} [data-key^='1:']").hover()
    page.wait_for_timeout(100)
    alone = page.evaluate(DRAWN, PART)
    page.locator(f"{SLIDE} [data-key^='2:']").hover()
    page.wait_for_timeout(100)
    assert len({whole, alone, page.evaluate(DRAWN, PART)}) == 3
    page.mouse.move(5, 300)
    page.wait_for_timeout(100)
    assert page.evaluate(DRAWN, PART) == whole
