"""The comparison of the introduction is calculated in the page. Here the backend does the same."""

import json
import re

import numpy as np
import pytest
from playwright.sync_api import expect
from test_page import address, browser  # noqa: F401

from algorithms.populations import ParticleSwarm
from services.playground import fair_test
from services.playground.own_data import Rows
from tests.unit import record_intro, record_slides

KEPT = json.loads((record_slides.FOLDER / "rivals.json").read_text("utf-8"))

COMPARE = """async ([x, y, order, folds, settings]) => {
    const live = await import("/js/intro/live/rivals.js");
    const cuts = live.cutsOf(x, y, live.partsOf(order, folds), folds), found = {};
    for (const rival of live.RIVALS) {
        const { trained, errors, fits } = live.folded(rival, cuts, settings);
        const said = fits.map((one, k) => Array.from(cuts[k].newX, one));
        const weights = fits.map((one) => one.weights ?? null);
        found[rival.name] = { trained, errors, said, weights };
    }
    return found;
}"""


@pytest.fixture(scope="module")
def page(browser, address):  # noqa: F811
    page = browser.new_page()
    # Only calculations are compared, so a small file of the same address is enough.
    page.goto(f"{address}assets/intro/sine.json")
    yield page
    page.close()


def given(count: int, noise: float, moved: bool) -> Rows:
    """The rows of the slide: fewer of them, with other noise, and with one that was dragged."""
    rows = record_slides.known_rows()
    x, y = rows.columns["x"][:count].copy(), rows.y[:count]
    y = 2 * np.sin(1.7 * x) + (y - 2 * np.sin(1.7 * x)) * noise / record_intro.NOISE
    if moved:
        x[3], y[3] = 0.4, -2.8
    return Rows({"x": x}, y)


CASES = {
    "recorded": (96, 0.25, False, 5, 8, 5),
    "dragged": (96, 0.25, True, 5, 12, 1),
    "noisy": (96, 0.9, True, 10, 3, 12),
    "few": (24, 0.25, False, 5, 12, 2),
    "half": (48, 0.5, True, 4, 1, 30),
}


@pytest.mark.parametrize("case", CASES)
def test_every_model_has_the_errors_of_the_backend(page, case):
    count, noise, moved, folds, degree, near = CASES[case]
    rows, test = given(count, noise, moved), fair_test.Test(folds=folds, rounds=1, scaled=False)
    x, y = rows.columns["x"], rows.y
    order = KEPT["orders"][str(count)]
    cuts = fair_test.splits(y, test)
    found = page.evaluate(
        COMPARE, [x.tolist(), y.tolist(), order, folds, {"degree": degree, "near": near}]
    )
    settings = record_slides.SETTINGS | {
        "polynomial": {"degree": degree},
        "neighbours": {"n_neighbors": near},
    }
    for name, values in settings.items():
        for k, (seen, new) in enumerate(cuts):
            told = [found[name][part][k] for part in ("trained", "errors")]
            again = record_slides.error_with(name, values, rows, (seen, new), k)
            sure = certain(name, x[seen], x[new], near)
            said = record_slides.said_by(name, values, rows, (seen, new), k)[new]
            np.testing.assert_allclose(
                np.array(found[name]["said"][k])[sure], said[sure], atol=1e-5
            )
            assert sure.mean() > 0.5, name
            if sure.all() and name != "neighbours":
                np.testing.assert_allclose(
                    told, again, rtol=1e-5, atol=1e-9, err_msg=f"{name}, fold {k}"
                )


def certain(name: str, seen: np.ndarray, new: np.ndarray, near: int) -> np.ndarray:
    """Where a model has one answer. Of two rows that are equally near, the rounding takes one."""
    if name not in ("neighbours", "tree") or near >= seen.size:
        return np.ones(new.size, dtype=bool)
    # A tree that has grown to its end cuts in the middle between two places.
    places, count = (seen, near) if name == "neighbours" else (np.unique(seen), 1)
    far = np.sort(np.abs(new[:, None] - places), axis=1)
    return far[:, count] - far[:, count - 1] > 1e-6


@pytest.mark.parametrize("case", CASES)
def test_the_formula_ends_where_the_swarm_of_the_lab_ends(page, case):
    count, noise, moved, folds, degree, near = CASES[case]
    rows, test = given(count, noise, moved), fair_test.Test(folds=folds, rounds=1, scaled=False)
    x, y = rows.columns["x"], rows.y
    found = page.evaluate(
        COMPARE,
        [
            x.tolist(),
            y.tolist(),
            KEPT["orders"][str(count)],
            folds,
            {"degree": degree, "near": near},
        ],
    )["own"]
    model, start = record_intro.model_of(record_intro.MODELS["sine"], record_intro.COSTS["squared"])
    for k, (seen, new) in enumerate(fair_test.splits(y, test)):
        learned = rows.take(seen)
        swarm, cost, _moving = fair_test.learned(
            model, lambda: ParticleSwarm({}), start, record_intro.STEPS, 0, learned
        )
        here = np.array(found["weights"][k])
        # Never higher than what the swarm of the lab finds.
        assert model.calculate_cost(learned, here) <= cost + 1e-9
        assert found["trained"][k] == pytest.approx(
            np.sqrt(2 * model.calculate_cost(learned, here)), rel=1e-9
        )
        if case == "recorded":
            np.testing.assert_allclose(here, swarm, atol=2e-3)
            own = fair_test.own(
                model,
                lambda: ParticleSwarm({}),
                start,
                record_intro.STEPS,
                0,
                rows,
                (seen, new),
                k,
                test,
            )
            assert found["errors"][k] == pytest.approx(own["error"], abs=2e-4)


def test_the_rows_are_shuffled_as_in_the_lab():
    assert KEPT == record_slides.rivals()


def test_the_interval_is_that_of_the_lab(page):
    rng = np.random.default_rng(2)
    for folds in (3, 5, 10):
        first, other = rng.uniform(0.2, 0.4, (2, folds))
        for rivals in (1, 5):
            errors = [first.tolist(), other.tolist(), *[first.tolist()] * (rivals - 1)]
            lab = fair_test.judge(errors, 1 / (folds - 1))[1]["against"]
            here = page.evaluate(
                "async (given) => (await import('/js/intro/live/rivals.js')).judge(...given)",
                [first.tolist(), other.tolist(), 1 / (folds - 1), rivals],
            )
            for name in ("mean", "low", "high"):
                assert here[name] == pytest.approx(lab[name], rel=1e-9)


def test_the_slide_begins_with_the_recorded_errors(page):
    rows = record_slides.known_rows()
    found = page.evaluate(
        COMPARE,
        [
            rows.columns["x"].tolist(),
            rows.y.tolist(),
            KEPT["orders"]["96"],
            5,
            {"degree": 8, "near": 5},
        ],
    )
    compared = json.loads(record_intro.FILE.read_text("utf-8"))["compared"]
    recorded = {one["name"]: one["errors"] for one in compared["folds"]}
    for name in ("own", "polynomial", "linear", "guess"):
        np.testing.assert_allclose(found[name]["errors"], recorded[name], atol=2e-4, err_msg=name)


# ---- The slide

SLIDE = 6


@pytest.fixture(scope="module")
def slide(browser, address):  # noqa: F811
    page = browser.new_page(viewport={"width": 1440, "height": 900}, reduced_motion="reduce")
    problems = []
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.goto(f"{address}intro.html")
    # Without a graphics chip the surface of the first slide takes its time.
    expect(page.locator("body")).to_have_attribute("data-ready", "", timeout=60_000)
    page.evaluate("(k) => document.querySelectorAll('#marks button')[k].click()", SLIDE)
    drawn = page.locator("#deck > section").nth(SLIDE)
    expect(drawn).to_have_attribute("data-drawn", "", timeout=60_000)
    expect(page.locator("#told")).to_have_text("Fold 5 of 5, 19 of 96 rows held back")
    yield page
    assert not problems
    page.close()


def value(page, line: int) -> float:
    """What a line of the calculation gives. A change is drawn on the next frame."""
    page.evaluate(
        "() => new Promise((go) => requestAnimationFrame(() => requestAnimationFrame(go)))"
    )
    told = page.locator("[data-show=rivals] .sum .line b").nth(line).inner_text()
    return float(told.replace("−", "-"))


def choose(page, name: str, number):
    field = page.locator("[data-show=rivals]").get_by_role("spinbutton", name=name)
    field.fill(str(number))
    field.press("Enter")


def test_a_dot_tells_its_error(slide):
    picture = slide.locator("[data-show=rivals] .picture")
    # Every dot is drawn again when the pointer comes to one of them.
    dots = picture.evaluate(
        """async (frame) => {
            const pen = CanvasRenderingContext2D.prototype, before = pen.arc, seen = new Map();
            pen.arc = function (x, y, ...rest) {
                if (this.canvas.parentElement === frame) seen.set(`${x} ${y}`, [x, y]);
                return before.call(this, x, y, ...rest);
            };
            const bar = document.getElementById("time");
            bar.dispatchEvent(new Event("input"));
            await new Promise((go) => setTimeout(go, 200));
            pen.arc = before;
            return [...seen.values()];
        }"""
    )
    box, lines = picture.bounding_box(), slide.locator("[data-show=rivals] .sum .line")
    below = [(x, y) for x, y in dots if y > 0.6 * box["height"]]
    compared = json.loads(record_intro.FILE.read_text("utf-8"))["compared"]["folds"]
    recorded = {one["name"]: one["errors"] for one in compared}
    names = {"a sin(b x)": "own", "Polynomial": "polynomial", "Linear": "linear", "Mean": "guess"}
    told = {}
    for x, y in below:
        slide.mouse.move(box["x"] + x, box["y"] + y)
        error = value(slide, 1)
        model = lines.nth(0).locator("small").inner_text().split(", ")[1].split(" at x")[0]
        fold = int(re.search(r"fold (\d)", lines.nth(1).locator("small").inner_text())[1])
        told[model, fold] = error
    slide.mouse.move(5, 300)
    assert len(told) >= 27
    known = [
        (one, name) for one in told for start, name in names.items() if one[0].startswith(start)
    ]
    assert len({name for _, name in known}) == 4
    for (model, fold), name in known:
        assert told[model, fold] == pytest.approx(recorded[name][fold - 1], rel=5e-4), (model, fold)


def test_a_dragged_row_changes_the_errors_and_undo_brings_them_back(slide):
    before = [value(slide, line) for line in range(4)]
    compared = json.loads(record_intro.FILE.read_text("utf-8"))["compared"]["folds"]
    recorded = {one["name"]: one["errors"] for one in compared}
    assert before[1] == pytest.approx(recorded["own"][4], abs=2e-4)
    assert before[2] == pytest.approx(np.mean(recorded["own"]), abs=2e-4)
    assert before[3] == pytest.approx(
        np.mean(recorded["polynomial"]) - np.mean(recorded["own"]), abs=2e-4
    )
    # The row that is furthest off stands at x = 2.18 and y = -0.5.
    # The axes go from -3.1 to 3.1 and from -3.15 to 3.15.
    picture = slide.locator("[data-show=rivals] .picture").bounding_box()
    left, right = picture["x"] + 52, picture["x"] + picture["width"] - 28
    top, foot = picture["y"] + 56, picture["y"] + picture["height"] - 36
    foot -= min(max(0.4 * picture["height"], 190), 330)

    def at(x, y):
        return left + (x + 3.1) / 6.2 * (right - left), foot - (y + 3.15) / 6.3 * (foot - top)

    slide.mouse.move(*at(2.18, -0.5))
    slide.mouse.down()
    slide.mouse.move(*at(2.18, 1), steps=3)
    slide.mouse.move(*at(2.18, 2.5), steps=3)
    slide.mouse.up()
    expect(slide.locator("[data-show=rivals] .sum small").first).to_contain_text("at x = 2.18")
    assert value(slide, 0) < before[0] - 2
    assert value(slide, 1) > before[1] + 0.3
    slide.locator("[data-show=rivals] .past button", has_text="Undo").click()
    expect(slide.locator("[data-show=rivals] .sum b").nth(1)).to_have_text(f"{before[1]}")
    assert [value(slide, line) for line in range(4)] == before


def test_the_sliders_and_the_rows_give_the_errors_of_the_backend(slide):
    rows, test = record_slides.known_rows(), fair_test.Test(folds=5, rounds=1, scaled=False)
    cuts = fair_test.splits(rows.y, test)

    def lab(name, rows=rows, **given):
        return np.mean([record_slides.error_with(name, given, rows, cut)[1] for cut in cuts])

    choose(slide, "Degree of the polynomial", 1)
    assert value(slide, 2) == pytest.approx(lab("polynomial", degree=1), abs=1e-3)
    choose(slide, "Neighbours k", 12)
    assert value(slide, 2) == pytest.approx(lab("neighbours", n_neighbors=12), abs=0.01)
    # Without noise only what the polynomial cannot follow is left.
    choose(slide, "Noise σ of the rows", 0)
    choose(slide, "Degree of the polynomial", 12)
    bare = lab("polynomial", given(96, 0, False), degree=12)
    assert value(slide, 2) == pytest.approx(bare, abs=1e-4) and bare < 0.05
    slide.get_by_text("24 rows", exact=True).click()
    expect(slide.locator("#told")).to_have_text("Fold 5 of 5, 4 of 24 rows held back")
    slide.get_by_role("button", name="One step back").click()
    expect(slide.locator("#told")).to_have_text("Fold 4 of 5, 5 of 24 rows held back")
    slide.locator("[data-show=rivals] .past button", has_text="Start over").click()
    expect(slide.locator("#told")).to_contain_text("of 96 rows")
