"""The methods of the lab on a whole table: every answer has to be the sum of its parts."""

import numpy as np
import pytest

from services.playground import methods, own_data, views
from services.playground.own_data import Rows
from services.playground.ready_models import READY, fitting

RULE = "3 x1 - 2 x2^2 + x3"


def table(rule=RULE, features=3, rows=120, noise=0.1):
    return own_data.make(rule, features, rows, noise, 0, 2, 0)


@pytest.mark.parametrize("name", READY)
@pytest.mark.parametrize("rule", [RULE, "max(0, sign(x1 + x2))"])
def test_a_ready_model_adds_up_to_what_it_says(name, rule):
    seen, new = table(rule, noise=0 if "sign" in rule else 0.1)
    if not fitting(name, 3, "sign" in rule):
        return
    held = {"x1": 0.4, "x2": -0.7, "x3": 0.2}
    told = methods.ready(name, seen, new, held)
    for step in told["steps"]:
        whole = step["why"][-1]["total"]
        assert whole == pytest.approx(step["here"], abs=2e-3 * max(1, abs(step["here"])))
        for block in step["why"]:
            if block["rows"]:
                assert sum(row["value"] for row in block["rows"]) == pytest.approx(block["total"])
        assert len(step["lines"]["x1"]) == methods.LINE
        assert len(step["new"]) == min(new.size, methods.MOST)


def test_the_strangest_row_is_the_one_that_was_moved():
    seen, _new = table()
    for column in seen.columns.values():
        column[7] = 9.0
    for kind in methods.ODD:
        last = methods.odd(kind, seen)["steps"][-1]["strange"]
        assert int(np.argmax(last)) == 7
    told = methods.odd("gaussian", seen)
    assert sum(told["parts"][7]) == pytest.approx(told["steps"][-1]["own"][7], rel=1e-3)


@pytest.mark.parametrize("kind", methods.GROUPS)
def test_groups_far_apart_are_found(kind):
    rng, where = np.random.default_rng(0), np.repeat([0, 1, 2], 40)
    x = np.array([[0, 0, 0, 0], [6, 0, 6, 0], [0, 6, 0, 6]])[where] + rng.normal(size=(120, 4))
    rows = Rows({f"x{j}": x[:, j] for j in range(4)}, np.zeros(120))
    labels = np.array(methods.groups(kind, rows, 3)["labels"][-1])
    for group in range(3):
        mine = labels[where == group]
        assert np.mean(mine == np.bincount(mine[mine >= 0]).argmax()) > 0.85
    assert len({*labels.tolist()} - {-1}) == 3


def test_a_mixture_gets_more_likely_with_every_step():
    seen, _new = table()
    score = methods.groups("mixture", seen, 3)["score"]
    assert all(b >= a - 1e-9 for a, b in zip(score, score[1:], strict=False))


def test_the_formula_behind_a_table_is_found():
    seen, new = table(noise=0.05, rows=200)
    told = methods.formula(seen, new)
    best = told["steps"][told["best"]]
    assert {*best["terms"]} == {"x1", "x2^2", "x3"}
    weights = dict(zip(best["terms"], best["weights"][1:], strict=True))
    assert weights == pytest.approx({"x1": 3, "x2^2": -2, "x3": 1}, abs=0.05)
    # y that hangs on nothing gets no formula.
    noise = Rows(seen.columns, np.random.default_rng(1).normal(size=seen.size))
    assert methods.formula(noise, new)["best"] == 0


def test_a_map_by_tsne_keeps_neighbours():
    seen, _new = table(rows=150)
    assert views.map_rows(seen, "tsne")["kept"] > 0.4


def test_no_two_questions_have_the_same_address():
    from app import create_app

    asked = [(rule.rule, *sorted(rule.methods)) for rule in create_app().url_map.iter_rules()]
    assert len(asked) == len(set(asked))
