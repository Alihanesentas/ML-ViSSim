"""The introduction shows numbers from a file. Here the backend calculates all of them again."""

import json
import re

import numpy as np
import pytest

from app import WEB_CLIENT
from tests.unit import record_intro

KEPT = json.loads(record_intro.FILE.read_text())
PAGE = re.sub(r"<[^>]+>", "", (WEB_CLIENT / "intro.html").read_text("utf-8"))


@pytest.fixture(scope="module")
def again():
    return record_intro.example()


def test_the_rows_and_their_parts(again):
    assert (KEPT["x"], KEPT["y"], KEPT["parts"]) == (again["x"], again["y"], again["parts"])
    assert [KEPT["parts"].count(part) for part in "tvh"] == [72, 24, 24]


def test_every_run_is_what_the_lab_calculates(again):
    runs = [*KEPT["bench"].values(), *KEPT["surface"]["runs"]]
    now = [*again["bench"].values(), *again["surface"]["runs"]]
    assert KEPT["bench"].keys() == again["bench"].keys()
    for kept, found in zip(runs, now, strict=True):
        for name in kept:
            np.testing.assert_allclose(kept[name], found[name], atol=2e-3, err_msg=name)
    for kept, found in zip(KEPT["terms"], again["terms"], strict=True):
        for name in ("gradient", "differences"):
            np.testing.assert_allclose(kept[name], found[name], atol=1e-5)
        for name in ("start", "end"):
            for what, value in kept[name].items():
                np.testing.assert_allclose(value, found[name][what], atol=2e-3)


def test_the_equation_is_one_more_term_of_the_cost():
    for kept in KEPT["terms"]:
        for name in ("start", "end"):
            one = kept[name]
            assert one["cost"] == pytest.approx(one["data"] + one["equation"])
            # The model is a sine, so its second derivative is -b² p.
            (a, b), x = one["w"], np.array(KEPT["x"])[[c == "t" for c in KEPT["parts"]]]
            left = (2.89 - b**2) * a * np.sin(b * x)
            assert one["equation"] == pytest.approx(kept["weight"] * np.mean(left**2), abs=1e-4)
        np.testing.assert_allclose(kept["gradient"], kept["differences"], atol=1e-4)


def test_the_comparison_never_sees_the_test_rows(again):
    kept, found = KEPT["compared"], again["compared"]
    assert (kept["known"], kept["unseen"]) == (96, 24)
    assert kept["test"] == pytest.approx(found["test"], abs=2e-3)
    for one, other in zip(kept["folds"], found["folds"], strict=True):
        assert (one["name"], one["label"]) == (other["name"], other["label"])
        # A forest or a network can differ a little from one version of scikit-learn to the next.
        np.testing.assert_allclose(one["errors"], other["errors"], atol=0.05)
    order = np.random.default_rng(0).permutation(120)[:24]
    assert sorted(order) == [k for k, part in enumerate(KEPT["parts"]) if part == "h"]


def test_the_words_quote_these_numbers():
    adam, swarm = (run["cost"][-1] for run in KEPT["surface"]["runs"])
    assert f"a local minimum with a cost of {adam:.2f}" in PAGE
    assert f"finds the sine, with a cost of {swarm:.2f}" in PAGE
    assert f"weight {KEPT['terms'][1]['weight']}" in PAGE
    assert f"a noise of {record_intro.NOISE} in the data" in PAGE
