"""The comparison of the introduction is calculated in the page. Here the backend calculates the same."""

import json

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
        found[rival.name] = { trained, errors, said, weights: fits.map((one) => one.weights ?? null) };
    }
    return found;
}"""


@pytest.fixture(scope="module")
def page(browser, address):  # noqa: F811
    page = browser.new_page()
    page.goto(f"{address}intro.html")
    yield page
    page.close()


def given(count: int, noise: float, moved: bool) -> Rows:
    """The rows of the slide: fewer of them, with other noise, and with one that was dragged away."""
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
            np.testing.assert_allclose(np.array(found[name]["said"][k])[sure], said[sure], atol=1e-5)
            assert sure.mean() > 0.5, name
            if sure.all() and name != "neighbours":
                np.testing.assert_allclose(told, again, rtol=1e-5, atol=1e-9, err_msg=f"{name}, fold {k}")


def certain(name: str, seen: np.ndarray, new: np.ndarray, near: int) -> np.ndarray:
    """Where a model has one answer. Two rows can be equally near, and then the rounding decides which one counts."""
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
        [x.tolist(), y.tolist(), KEPT["orders"][str(count)], folds, {"degree": degree, "near": near}],
    )["own"]
    model, start = record_intro.model_of(
        record_intro.MODELS["sine"], record_intro.COSTS["squared"]
    )
    for k, (seen, new) in enumerate(fair_test.splits(y, test)):
        learned = rows.take(seen)
        swarm, cost, _moving = fair_test.learned(
            model, lambda: ParticleSwarm({}), start, record_intro.STEPS, 0, learned
        )
        here = np.array(found["weights"][k])
        # Never higher than what the swarm of the lab finds, and where both are in the same valley they are at the same place.
        assert model.calculate_cost(learned, here) <= cost + 1e-9
        assert found["trained"][k] == pytest.approx(
            np.sqrt(2 * model.calculate_cost(learned, here)), rel=1e-9
        )
        if case == "recorded":
            np.testing.assert_allclose(here, swarm, atol=2e-3)
            own = fair_test.own(
                model, lambda: ParticleSwarm({}), start, record_intro.STEPS, 0, rows, (seen, new), k, test
            )
            assert found["errors"][k] == pytest.approx(own["error"], abs=2e-4)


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
