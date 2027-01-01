"""The overview of the introduction calculates its two runs in the page, as the backend does."""

import json
import re
from base64 import b64decode
from itertools import product

import numpy as np
import pytest
from playwright.sync_api import expect
from test_intro_page import open_at, rests  # noqa: F401
from test_page import address, browser  # noqa: F401

from services.playground import walks
from tests.unit import record_intro

KEPT = json.loads(record_intro.FILE.read_text())["surface"]
STEPS = 120
NAMES = {
    "adam": ("Adam", "beta1"),
    "momentum": ("Momentum", "momentum"),
    "descent": ("GradientDescent", None),
}
STARTS = [(1.0, 0.5), (-2.4, 1.1), (0.3, -2.2), (2.9, 2.5), (0.0, 0.0)]
# The last rate of each runs away. With a large b the last digit of a sine decides where the next
# step goes: what two machines differ by grows about a thousandfold with every step there, from
# 1e-16 at the start to 1e-6 after four steps. So the start and three steps have to be the same.
RATES = {
    "adam": (0.05, 0.2, 0.9, 6.0),
    "momentum": (0.02, 0.1, 1.5, 9.0),
    "descent": (0.05, 0.2, 2.0, 7.0),
}
SAME = 4
LIVE = """async (given) => {
    const live = await import("/js/intro/live/surface.js");
    const { rowsOf } = await import("/js/intro/models.js");
    const sine = await (await fetch("/assets/intro/sine.json")).json();
    const table = live.tableOf(rowsOf(sine, "clean", "t"));
    const numbers = (list) => [...list].map((v) => (Number.isNaN(v) ? null : v));
    return {
        runs: given.follow.map(([method, rate, memory, start]) =>
            live.descend(table, { method, rate, memory }, start)),
        swarms: given.fly.map(([count, start]) => live.fly(table, { count }, start))
            .map((run) => ({ ...run, places: numbers(run.places) })),
        luck: given.luck.map(([words, count]) => [...live.randoms(words, count)]),
    };
}"""


@pytest.fixture(scope="module")
def sine():
    seen, _, new = record_intro.split(*record_intro.tables()["clean"])
    return (
        *record_intro.model_of(record_intro.MODELS["sine"], record_intro.COSTS["squared"]),
        seen,
        new,
    )


@pytest.fixture(scope="module")
def paper(browser, address):  # noqa: F811
    """A small file is enough for the modules. They need nothing of a page."""
    page = browser.new_page()
    page.goto(f"{address}assets/intro/sine.json")
    yield page
    page.close()


def rated():
    return [(method, rate) for method, rates in RATES.items() for rate in rates]


def asked(paper, follow=(), fly=(), luck=()):
    return paper.evaluate(LIVE, {"follow": list(follow), "fly": list(fly), "luck": list(luck)})


def backend(sine, name, settings, start):
    model, _, seen, new = sine
    return walks.run(model, seen, new, [(name, settings)], np.array(start), STEPS)[0]


def test_every_step_is_the_one_of_the_backend(paper, sine):
    cases = [(*one, start) for one, start in product(rated(), STARTS)]
    given = [(method, rate, 0.9 * bool(NAMES[method][1]), start) for method, rate, start in cases]
    ends = set()
    for (method, rate, start), run in zip(cases, asked(paper, given)["runs"], strict=True):
        name, memory = NAMES[method]
        settings = {"learning_rate": rate} | ({memory: 0.9} if memory else {})
        known, case = backend(sine, name, settings, start), f"{method} {rate} from {start}"
        assert run["stop"] == known["stop"], case
        away = known["stop"] == "diverged"
        assert abs(len(run["path"]) - len(known["path"])) <= (3 if away else 0), case
        most = SAME if away else len(known["path"])
        slopes = [float(np.hypot(*one)) for one in run["slope"]]
        for found, name in ((run["path"], "path"), (run["cost"], "cost"), (slopes, "slope")):
            np.testing.assert_allclose(
                found[:most], known[name][:most], rtol=1e-6, atol=1e-6, err_msg=f"{case} {name}"
            )
        ends.add(run["stop"])
    # Runs of all steps, some that cannot begin because the gradient is 0, and some that run away
    assert ends == {"steps", "flat", "diverged"}


def test_a_step_is_made_of_what_the_page_says(paper):
    """The numbers of the calculation: their means, the step, and the place it leads to."""
    for run in asked(
        paper,
        [
            ("adam", 0.05, 0.9, (1, 0.5)),
            ("momentum", 0.1, 0.7, (1, 0.5)),
            ("descent", 0.1, 0, (1, 0.5)),
        ],
    )["runs"]:
        ways = np.array([one["way"] for one in run["moved"]])
        np.testing.assert_allclose(np.diff(run["path"], axis=0), ways[:-1], atol=1e-12)


def test_the_swarm_flies_as_in_the_backend(paper, sine):
    cases = [*((12, start) for start in STARTS), (2, (1.0, 0.5)), (40, (1.0, 0.5))]
    for (count, start), run in zip(cases, asked(paper, fly=cases)["swarms"], strict=True):
        known = backend(sine, "ParticleSwarm", {"birds": count}, start)
        np.testing.assert_allclose(
            run["cost"], known["cost"], atol=1e-6, err_msg=f"{count} {start}"
        )
        np.testing.assert_allclose(
            run["path"], known["path"], atol=1e-4, err_msg=f"{count} {start}"
        )
        if known["stop"] == "flat":
            assert len(run["path"]) == 1
            continue
        places = np.array(run["places"], float).reshape(STEPS + 1, count, 2)
        assert np.isnan(places[0]).all()
        np.testing.assert_allclose(places[1:], np.array(known["company"]["places"][1:]), atol=1e-3)


def test_its_random_numbers_are_those_of_numpy(paper):
    words = [[0, 0], [0, 1], [0, 119], [7, 300]]
    for given, found in zip(
        words, asked(paper, luck=[(one, 200) for one in words])["luck"], strict=True
    ):
        assert found == np.random.default_rng(given).random(200).tolist()


def test_the_first_runs_are_the_recorded_ones(paper):
    found = asked(paper, [("adam", 0.05, 0.9, (1, 0.5))], [(12, (1, 0.5))])
    for run, kept in zip((found["runs"][0], found["swarms"][0]), KEPT["runs"], strict=True):
        np.testing.assert_allclose(run["path"], kept["path"], atol=1e-4)
        np.testing.assert_allclose(run["cost"], kept["cost"], atol=1e-5)
        np.testing.assert_allclose(run["slope"], kept["slope"], atol=1e-4)
    places = np.frombuffer(b64decode(KEPT["particles"]), "<f4")[24:]
    np.testing.assert_allclose(found["swarms"][0]["places"][24:], places, atol=1e-3)


def words(page):
    return page.locator("#told").inner_text()


def numbers(page):
    """The place and the cost that the calculation of this moment begins with."""
    last = page.locator(".slide[data-show=surface] .line").last.locator("small").inner_text()
    found = re.match(r"\((\S+), (\S+)\)", last.replace("−", "-"))
    return float(found[1]), float(found[2])


def begin(page):
    """Stops at the start of both runs."""
    page.evaluate(
        "() => { const bar = document.getElementById('time'); bar.value = 0;"
        " bar.dispatchEvent(new Event('input')); }"
    )


@pytest.mark.parametrize("flat", [False, True])
def test_the_start_is_set_and_dragged_on_the_surface(browser, address, flat):  # noqa: F811
    page = browser.new_context(
        viewport={"width": 1440, "height": 900}, reduced_motion="reduce"
    ).new_page()
    problems = []
    page.on("pageerror", lambda error: problems.append(str(error)))
    if flat:
        page.add_init_script(
            """const before = HTMLCanvasElement.prototype.getContext;
            HTMLCanvasElement.prototype.getContext = function (kind, ...rest) {
                return kind.startsWith("webgl") ? null : before.call(this, kind, ...rest);
            };"""
        )
    page.goto(f"{address}intro.html")
    rests(page, 0)
    undo = page.get_by_role("button", name="Undo").first
    box = page.locator(".slide[data-show=surface] .picture").bounding_box()
    x, y = box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5
    begin(page)
    assert numbers(page) == (1, 0.5)
    first = words(page)
    page.mouse.click(x, y)
    page.wait_for_timeout(200)
    begin(page)
    clicked = numbers(page)
    assert clicked != (1, 0.5) and words(page) != first
    # The start is under the pointer now, so that the hand takes it along.
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x - 90, y + 40, steps=8)
    page.mouse.up()
    page.wait_for_timeout(200)
    begin(page)
    assert numbers(page) != clicked
    expect(page.get_by_role("button", name="Front view").first).to_be_hidden()
    undo.click()
    page.wait_for_timeout(200)
    begin(page)
    assert numbers(page) == clicked
    assert not problems
    page.context.close()


def test_a_rate_that_is_too_large_runs_away(open_at):  # noqa: F811
    page = open_at("desk")
    slide = page.locator(".slide[data-show=surface]")
    slide.get_by_text("Gradient descent", exact=True).first.click()
    rate = slide.get_by_role("spinbutton", name="Learning rate η")
    rate.fill("7")
    rate.press("Enter")
    expect(page.locator("#told")).to_have_text(re.compile(r"^Diverged at step \d+, swarm 0\.03"))
    step = int(re.search(r"step (\d+)", words(page))[1])
    told = page.evaluate(
        """async () => {
            const live = await import("/js/intro/live/surface.js");
            const { rowsOf } = await import("/js/intro/models.js");
            const sine = await (await fetch("/assets/intro/sine.json")).json();
            const table = live.tableOf(rowsOf(sine, "clean", "t"));
            return live.descend(table, { method: "descent", rate: 7 }, [1, 0.5]).path.length;
        }"""
    )
    assert step == told
    # The colours of the slider have a gap where it diverges.
    slider = slide.get_by_role("slider", name="Learning rate η, slider")
    expect(slider).to_have_attribute("title", re.compile("a gap where it diverges"), timeout=15_000)


def test_the_numbers_of_the_calculation_give_its_values(open_at):  # noqa: F811
    page = open_at("desk")
    page.evaluate(
        "() => { const bar = document.getElementById('time'); bar.value = 250;"
        " bar.dispatchEvent(new Event('input')); }"
    )
    lines = page.locator(".slide[data-show=surface] .line")
    expect(lines).to_have_count(4)

    def read(k):
        said = [lines.nth(k).locator(part).inner_text() for part in ("small", "b")]
        return [
            [float(v) for v in re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", plain(one))] for one in said
        ]

    def plain(text):
        text = text.replace("−", "-").translate(str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "-0123456789"))
        return re.sub(r"- (?=\d)", "-", re.sub(r"×10(-?\d+)", r"e\1", text))

    for k in (1, 2):
        (keep, a, b, rest, ga, gb), value = read(k)
        np.testing.assert_allclose(
            [keep * a + rest * ga, keep * b + rest * gb], value, rtol=0.02, atol=2e-3
        )
    found, value = read(3)
    (a, b, eta), (there_m, there_v), m, v = found[:3], found[-2:], read(1)[1], read(2)[1]
    ways = [eta * (m[k] / there_m) / np.sqrt(v[k] / there_v) for k in (0, 1)]
    np.testing.assert_allclose([a + ways[0], b + ways[1]], value, atol=0.01)
