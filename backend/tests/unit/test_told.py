"""The equations that the simulations show in the lab: the numbers in a formula give what stands behind it.

What stands behind a formula comes from the calculation of the step itself, so a formula that is not the
one that was calculated is found here.
"""

import ast
from types import SimpleNamespace

import numpy as np
import pytest

from algorithms import ALGORITHMS
from core.told import packed
from labs import LABS
from labs.lab import Choice
from models.own_activation import activation_of
from recipes.worked import TOO_MANY
from services import DataService
from services.data.plane_data import make_points
from services.networks.equations import told
from services.networks.training_service import Net, Plan, walk
from services.surfaces.model_service import ModelService
from services.surfaces.simulation_service import walk as steps_of

ALL = [(lab, method) for lab, one in LABS.items() for method in one.methods]
KNOWN = {
    "exp": np.exp, "log": np.log, "sqrt": np.sqrt, "tanh": np.tanh, "sin": np.sin, "cos": np.cos,
    "abs": np.abs, "sign": np.sign, "max": np.maximum, "min": np.minimum, "floor": np.floor, "pi": np.pi,
    "softplus": lambda v: np.logaddexp(0, v), "atan": np.arctan, "atan2": np.arctan2, "sigmoid": lambda v: 1 / (1 + np.exp(-v)), "relu": lambda v: np.maximum(v, 0),
}  # fmt: skip


def right(text: str) -> str:
    return text.split(" = ", 1)[-1]


def calculated(text: str, given: dict) -> float:
    code = ast.parse(right(text).replace("^", "**"), mode="eval")
    names = {node.id for node in ast.walk(code) if isinstance(node, ast.Name)}
    assert set(given) <= names, f"{text}: {set(given) - names} stand nowhere"
    assert names <= set(given) | set(KNOWN), (
        f"{text}: {names - set(given) - set(KNOWN)} have no number"
    )
    with np.errstate(all="ignore"):
        return float(eval(compile(code, text, "eval"), KNOWN | given))  # noqa: S307, texts of this app


def check(equations: list[dict]) -> int:
    """How many formulas have been calculated again."""
    count, known = 0, {}
    for one in equations:
        assert one["lead"] and one["rows"]
        count += lines(one["rows"], one.get("total"), known)
    return count


def lines(rows, total, known) -> int:
    count = 0
    for row in rows:
        text, value, given = row["text"], row["value"], row.get("given")
        if given:
            found = calculated(text, given)
            assert found == pytest.approx(value, rel=1e-6, abs=1e-9, nan_ok=True), (text, given)
            count += 1
        # A letter means one thing in a step.
        named = dict(given or {})
        if " = " in text and not row.get("words"):
            named[text.split(" = ")[0]] = value
        for name, number in named.items():
            assert known.setdefault(name, number) == pytest.approx(
                number, rel=1e-9, abs=1e-12, nan_ok=True
            ), (name, text)
        for inner in row.get("below", []):
            count += lines(inner["rows"], inner["total"], dict(known))
    if total:
        found = sum(row["value"] for row in rows)
        assert found == pytest.approx(total["value"], rel=1e-6, abs=1e-8), total
    return count


def usual(lab, method, **other):
    one = LABS[lab]
    settings = (*one.settings, *one.methods[method].settings)
    chosen = {s.name: next(iter(s.options)) if isinstance(s, Choice) else s.value for s in settings}
    return SimpleNamespace(added=[], table=None, **chosen | other)


@pytest.mark.parametrize(("lab", "method"), ALL)
def test_the_numbers_of_a_lab_give_what_it_shows(lab, method):
    frames = list(LABS[lab].methods[method].run(usual(lab, method)))
    counts = [check(frame.math) for frame in frames]
    # At the beginning there may be nothing yet to put in.
    assert all(counts[1:]), f"no formula at step {frames[1 + counts[1:].index(0)].step}"
    assert len(str(packed(frames[-1].math))) < 12_000


@pytest.mark.parametrize(
    "optimizer", ["sgd", "momentum", "adam", "adagrad", "rmsprop", "muon", "adamw"]
)
@pytest.mark.parametrize("activation", ["tanh", "sigmoid", "relu", "softplus", "sine"])
def test_the_numbers_of_a_network(optimizer, activation):
    plan = Plan(layers=(9, 5), epochs=6, optimizer=optimizer, activation=activation, penalty=0.01)
    seen = make_points("moons", 60, 0.1, 0, 0)
    path, _ended, last = walk(net := Net(plan.layers, activation_of(activation)), plan, seen, True)
    assert (walk(net, plan, seen)[0] == path).all()
    for epoch, w in enumerate(path):
        assert check(told(net, plan, w, seen, last.get(epoch))) > (15 if epoch else 14)


@pytest.mark.parametrize("name", sorted(TOO_MANY))
def test_the_numbers_of_an_algorithm_with_many_places(name):
    model, algorithm = ModelService().get("himmelblau"), ALGORITHMS.get(name)({})
    data, start = DataService().generate("curve", seed=1), np.array([-1.0, 2.0])
    path, _costs, _why = steps_of(model, algorithm, data, start, 12)
    algorithm.telling, memory, w = True, {}, start
    for k in range(len(path) - 1):
        w = algorithm.step(model, data, w, k, memory)
        # Whoever tells walks the same way.
        assert (w == path[k + 1]).all() and check(algorithm.told)
