"""Training, validation and test rows: who sees which, and what the validation rows say."""

import numpy as np
import pytest

from algorithms import ALGORITHMS
from core.errors import InvalidInput
from services.playground.own_data import make, parts_of_table, with_validation
from services.playground.own_model import Formulas, OwnModel
from services.playground.walks import walk

SQUARED = "(p - y)^2 / 2"
HOMES = "size,rooms,price\n" + "\n".join(
    f"{40 + 7 * k},{1 + k % 4},{100 + 9 * k + k * 13 % 17}" for k in range(50)
)


def model_of(formula, columns):
    formulas = Formulas(formula, SQUARED, columns)
    return OwnModel(formulas, formulas.weights, {})


def learned(model, seen, valid, new, algorithm="LBFGS", steps=40):
    start = np.linspace(-0.5, 0.9, len(model.learned))
    return walk(model, seen, new, ALGORITHMS.get(algorithm)({}), start, steps, valid=valid)


@pytest.fixture
def ask(client):
    def ask(path="run_playground", **more):
        plan = {
            "formula": "a + b * x",
            "loss": SQUARED,
            "data": {"formula": "2 * x", "rows": 100, "noise": 0.3},
            "walkers": [{"algorithm": "LBFGS"}],
            "steps": 20,
        }
        return client.post(f"/{path}", json=plan | more)

    return ask


# ---- Who is in which part


def test_a_table_is_cut_into_three_parts_that_share_no_row():
    parts = parts_of_table(HOMES, "price", True, 0.2, 0.3, 4)
    assert [one.size for one in parts] == [25, 15, 10]
    assert sorted(np.concatenate([one.places for one in parts])) == list(range(50))


def test_the_test_rows_stay_the_same_whatever_is_validated():
    _seen, none, new = parts_of_table(HOMES, "price", True, 0.2, 0, 4)
    assert none is None
    for share in (0.1, 0.3, 0.5):
        assert (parts_of_table(HOMES, "price", True, 0.2, share, 4)[2].places == new.places).all()


def test_the_scale_comes_from_the_training_rows_alone():
    seen, valid, new = parts_of_table(HOMES, "price", True, 0.2, 0.2, 1)
    raw = parts_of_table(HOMES, "price", False, 0.2, 0.2, 1)
    for name in seen.columns:
        middle, wide = raw[0].columns[name].mean(), raw[0].columns[name].std()
        for scaled, plain in zip((seen, valid, new), raw, strict=True):
            assert scaled.columns[name] == pytest.approx((plain.columns[name] - middle) / wide)


def test_made_rows_are_shared_out_and_tested_on_new_ones():
    made, _new = make("sin(x)", 1, 80, 0.2, 0, 3, 0)
    seen, valid = with_validation(made, 0.25, 0)
    assert (seen.size, valid.size) == (60, 20)
    assert sorted([*seen.y, *valid.y]) == sorted(made.y) and not {*seen.y} & {*valid.y}
    assert with_validation(made, 0, 0) == (made, None)


@pytest.mark.parametrize(
    ("share", "validation", "says"),
    [
        (0.2, 0.05, "50 rows are too few for this split: 38 for training, 2 for validation"),
        (0.05, 0.2, "2 for testing"),
    ],
)
def test_a_part_that_is_too_small_is_refused_with_its_numbers(share, validation, says):
    with pytest.raises(InvalidInput, match=says):
        parts_of_table(HOMES, "price", True, share, validation, 0)


def test_too_few_made_rows_are_refused_as_well(ask):
    data = {"formula": "2 * x", "rows": 12, "validation": 0.2}
    answer = ask(data=data)
    assert answer.status_code == 400
    assert "12 rows are too few" in answer.get_json()["error"]
    assert "0 %" in answer.get_json()["error"]


# ---- What the training sees


@pytest.mark.parametrize("algorithm", ["LBFGS", "Adam"])
def test_neither_validation_nor_test_rows_change_a_step(algorithm):
    model = model_of("w0 + w1 * size + w2 * rooms", ("size", "rooms"))
    seen, valid, new = parts_of_table(HOMES, "price", True, 0.2, 0.2, 0)
    path = learned(model, seen, valid, new, algorithm)["path"]
    for one in (valid, new):
        one.y[:] = -999
    assert (learned(model, seen, valid, new, algorithm)["path"] == path).all()
    assert (learned(model, seen, None, new, algorithm)["path"] == path).all()


def test_the_validation_cost_is_the_cost_of_those_rows_and_knows_no_test_row():
    model = model_of("w0 + w1 * size + w2 * rooms", ("size", "rooms"))
    seen, valid, new = parts_of_table(HOMES, "price", True, 0.2, 0.2, 0)
    found = learned(model, seen, valid, new)
    by_hand = [np.mean((model.predict(valid, w) - valid.y) ** 2) / 2 for w in found["path"]]
    assert found["valid"] == pytest.approx(by_hand)
    new.y[:] = 0
    assert learned(model, seen, valid, new)["valid"] == found["valid"]


def test_a_network_that_is_too_large_costs_least_before_its_end():
    made, new = make("sin(x)", 1, 40, 0.35, 0, 3, 3)
    seen, valid = with_validation(made, 0.4, 3)
    model = model_of("sum(i, 1, 8, v[i]*tanh(a[i]*x + b[i])) + c", ("x",))
    found = learned(model, seen, valid, new, steps=300)
    best = int(np.argmin(found["valid"]))
    assert 0 < best < len(found["valid"]) - 1
    assert found["valid"][-1] > 1.3 * found["valid"][best]
    assert found["cost"][-1] < found["cost"][best]


# ---- The interface


def test_the_answer_has_the_validation_rows_only_if_asked(ask):
    without = ask().get_json()
    assert "valid" not in without and "valid" not in without["runs"][0]
    data = {"formula": "2 * x", "rows": 100, "noise": 0.3, "validation": 0.2}
    answer = ask(data=data).get_json()
    [run] = answer["runs"]
    assert (answer["rows"], answer["valid_rows"], len(answer["valid"]["y"])) == (80, 20, 20)
    assert len(run["valid"]) == len(run["cost"]) == len(run["new"])
    # The new rows are the ones from before.
    assert answer["new"] == without["new"]


def test_a_cross_validation_takes_the_same_rows_as_before(ask):
    data = {"formula": "2 * x", "rows": 100, "noise": 0.3}
    plain, checked = (
        ask("begin_test", data=data | more).get_json() for more in ({}, {"validation": 0.3})
    )
    assert plain == checked


def test_an_equation_has_nothing_to_validate(ask):
    law = [{"text": "diff(p, x) = -p", "weight": 1}, {"text": "at(p, x, 0) = 1", "weight": 1}]
    data = {"formula": "", "rows": 30, "columns": [{"name": "x", "low": 0, "high": 2}]}
    answer = ask(
        formula="a * x + b * x^2 + c", loss="", equations=law, data=data | {"validation": 0.2}
    )
    assert answer.status_code == 200 and "valid" not in answer.get_json()


def test_groups_come_from_the_training_rows_and_reach_the_validation_rows(ask):
    data = {"kind": "table", "content": HOMES, "target": "price", "validation": 0.2}
    more = {"added": [{"kind": "groups", "count": 3}]}
    answer = ask(formula="w0 + w1 * size + w2 * g2", data=data | more).get_json()
    assert set(answer["valid"]["columns"]) == {"size", "rooms", "g2", "g3"}
