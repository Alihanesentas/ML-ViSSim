"""The overview of the introduction calculates its two runs in the page. The backend calculates them as well."""

import json
import re
from base64 import b64decode
from itertools import product

import numpy as np
import pytest
from playwright.sync_api import expect
from test_intro_page import open_at, rests  # noqa: F401
from test_page import address, browser  # noqa: F401

from algorithms import ALGORITHMS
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
# Every rate with whether the run is calm there. After a jump the last digit decides where the next one goes.
RATES = {
    "adam": [(0.05, True), (0.2, True), (0.9, False), (6.0, False)],
    "momentum": [(0.02, True), (0.1, True), (1.5, False), (9.0, False)],
    "descent": [(0.05, True), (0.2, True), (2.0, False), (7.0, False)],
}
LIVE = """async (given) => {
    const live = await import("/js/intro/live/surface.js"), { rowsOf } = await import("/js/intro/models.js");
    const sine = await (await fetch("/assets/intro/sine.json")).json(), table = live.tableOf(rowsOf(sine, "clean", "t"));
    const runs = given.follow.map(([method, rate, memory, start]) => live.descend(table, { method, rate, memory }, start));
    const swarms = given.fly.map(([count, start]) => live.fly(table, { count }, start)).map(({ places, ...run }) => ({ ...run, places: [...places].map((v) => (Number.isNaN(v) ? null : v)) }));
    return { runs, swarms, luck: given.luck.map(([words, count]) => [...live.randoms(words, count)]) };
}"""


@pytest.fixture(scope="module")
def sine():
    seen, _, new = record_intro.split(*record_intro.tables()["clean"])
    return (*record_intro.model_of(record_intro.MODELS["sine"], record_intro.COSTS["squared"]), seen, new)


@pytest.fixture(scope="module")
def paper(browser, address):  # noqa: F811
    """A page that only gives the modules their place."""
    page = browser.new_page()
    page.goto(f"{address}intro.html")
    yield page
    page.close()


def asked(paper, follow=(), fly=(), luck=()):
    return paper.evaluate(LIVE, {"follow": list(follow), "fly": list(fly), "luck": list(luck)})


def backend(sine, name, settings, start):
    model, _, seen, new = sine
    return walks.run(model, seen, new, [(name, settings)], np.array(start), STEPS)[0]


def test_every_step_is_the_one_of_the_backend(paper, sine):
    cases = [(method, rate, start, calm) for method in NAMES for (rate, calm), start in product(RATES[method], STARTS)]
    found = asked(paper, [(method, rate, 0.9 if NAMES[method][1] else 0, start) for method, rate, start, _ in cases])
    ends = set()
    for (method, rate, start, calm), run in zip(cases, found["runs"], strict=True):
        name, memory = NAMES[method]
        known = backend(sine, name, {"learning_rate": rate} | ({memory: 0.9} if memory else {}), start)
        case = f"{method} {rate} from {start}"
        most = len(known["path"]) if calm else min(len(known["path"]), 9)
        path, cost = np.array(run["path"]), np.array(run["cost"])
        np.testing.assert_allclose(path[:most], known["path"][:most], rtol=1e-6, atol=1e-6, err_msg=case)
        np.testing.assert_allclose(cost[:most], known["cost"][:most], rtol=1e-6, atol=1e-6, err_msg=case)
        slopes = [float(np.hypot(*one)) for one in run["slope"][:most]]
        np.testing.assert_allclose(slopes, known["slope"][:most], rtol=1e-5, atol=1e-6, err_msg=case)
        assert run["stop"] == known["stop"], case
        if calm or known["stop"] != "steps":
            assert abs(len(path) - len(known["path"])) <= (0 if calm else 2), case
        ends.add(run["stop"])
    # Runs that end well, one that cannot begin, and some that run away
    assert ends == {"steps", "flat", "diverged"}


def test_a_step_is_made_of_what_the_page_says(paper):
    """The numbers of the calculation: their means, the step, and the place it leads to."""
    for run in asked(paper, [("adam", 0.05, 0.9, (1, 0.5)), ("momentum", 0.1, 0.7, (1, 0.5)), ("descent", 0.1, 0, (1, 0.5))])["runs"]:
        ways = np.array([one["way"] for one in run["moved"]])
        np.testing.assert_allclose(np.diff(run["path"], axis=0), ways[:-1], atol=1e-12)


def test_the_swarm_flies_as_in_the_backend(paper, sine):
    cases = [*((12, start) for start in STARTS), (2, (1.0, 0.5)), (40, (1.0, 0.5))]
    for (count, start), run in zip(cases, asked(paper, fly=cases)["swarms"], strict=True):
        known = backend(sine, "ParticleSwarm", {"birds": count}, start)
        np.testing.assert_allclose(run["cost"], known["cost"], atol=1e-6, err_msg=f"{count} {start}")
        np.testing.assert_allclose(run["path"], known["path"], atol=1e-4, err_msg=f"{count} {start}")
        places = np.array(run["places"], float).reshape(STEPS + 1, count, 2)
        assert np.isnan(places[0]).all()
        np.testing.assert_allclose(places[1:], np.array(known["company"]["places"][1:]), atol=1e-3)


def test_its_random_numbers_are_those_of_numpy(paper):
    words = [[0, 0], [0, 1], [0, 119], [7, 300]]
    for given, found in zip(words, asked(paper, luck=[(one, 200) for one in words])["luck"], strict=True):
        assert found == np.random.default_rng(given).random(200).tolist()


def test_the_first_runs_are_the_recorded_ones(paper):
    found = asked(paper, [("adam", 0.05, 0.9, (1, 0.5))], [(12, (1, 0.5))])
    for run, kept in zip((found["runs"][0], found["swarms"][0]), KEPT["runs"], strict=True):
        np.testing.assert_allclose(run["path"], kept["path"], atol=1e-4)
        np.testing.assert_allclose(run["cost"], kept["cost"], atol=1e-5)
        np.testing.assert_allclose(run["slope"], kept["slope"], atol=1e-4)
    places = np.frombuffer(b64decode(KEPT["particles"]), "<f4")[24:]
    np.testing.assert_allclose(found["swarms"][0]["places"][24:], places, atol=1e-3)
