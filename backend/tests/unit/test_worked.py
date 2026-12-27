"""The steps with their numbers, and the notebook."""

import json
import math
import re

import numpy as np
import pytest

from algorithms import ALGORITHMS
from core.expressions import FUNCTIONS
from models import configure
from models.own_function import OwnFunction, Window
from recipes.notebook import PLANS, Walker, notebook
from recipes.worked import TOO_MANY, worked_steps
from services import DataService
from services.surfaces.model_service import ModelService
from services.surfaces.simulation_service import walk

CURVE = DataService().generate("curve", seed=1)
CLASSES = DataService().generate("classes", seed=1)
MODELS = ModelService()
SHOWN = [a.name for a in ALGORITHMS if a.name not in TOO_MANY]
RULE = "m = 0.9 m + (1 - 0.9) g\nw = w - rate * m / (sqrt(abs(m)) + 1e-8) - e^(-t) * max(g, 0)"


def made(name, **given):
    if name == "OwnRule":
        given = {"rule": RULE, "rate": 0.05} | given
    return ALGORITHMS.get(name)(given)


def numbers(text):
    """The number, the pair or the table in a text."""
    text = re.sub(r"·10([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)", lambda m: "e" + m[1].translate(PLAIN), text)
    return [float(n) for n in re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", text.replace("−", "-"))]


PLAIN = str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "-0123456789")


def calculated(text):
    """What comes out when somebody types the line into a calculator."""
    text = re.sub(r"·10([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)", lambda m: "e" + m[1].translate(PLAIN), text)
    text = re.sub(r"([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)", lambda m: "**" + m[1].translate(PLAIN), text)
    text = re.sub(r"\|(\([^|]*,[^|]*\))\|", r"math.hypot\1", text)
    text = re.sub(r"√\|([^|]*)\|", r"math.sqrt(abs(\1))", text)
    text = re.sub(r"\|([^|]*)\|", r"abs(\1)", text)
    text = re.sub(r"√(\d[\d.]*(?:e-?\d+)?)", r"math.sqrt(\1)", text).replace("√(", "math.sqrt(")
    text = text.replace("larger of ", "max").replace("smaller of ", "min").replace("mod", "%")
    text = text.replace("·", "*").replace("^", "**").replace("−", "-")
    return eval(text, {"math": math, "sign": lambda v: (v > 0) - (v < 0)})  # noqa: S307


PAIR = re.compile(r"(?<!of )(?<!\|)\(−?\d[^()]*, [^()]*\)")


@pytest.mark.parametrize("name", SHOWN)
def test_the_lines_lead_where_the_walk_goes(name):
    model, algorithm = MODELS.get("curve_regression"), made(name)
    start = np.array([-1.0, 2.0])
    path, _costs, _why = walk(model, algorithm, CURVE, start, 12)
    steps = worked_steps(model, algorithm, CURVE, start, 0, len(path) - 1)
    assert len(steps) == len(path) - 1
    for lines, w in zip(steps, path[1:], strict=True):
        places = [line["value"] for line in lines if line["name"] == "w"]
        # Where a random jump is not taken, the ball stays and no line moves it.
        if places:
            assert numbers(places[-1]) == pytest.approx(w.tolist(), rel=1e-4)


@pytest.mark.parametrize("name", SHOWN)
def test_a_calculator_agrees_with_every_line(name):
    """The numbers in a line, as they are written there, give the result beside it."""
    model, algorithm, checked = MODELS.get("himmelblau"), made(name), 0
    if not type(algorithm).works_with(model):
        model = MODELS.get("curve_regression")
    for lines in worked_steps(model, algorithm, CURVE, np.array([-1.0, 2.0]), 0, 4):
        for line in lines:
            if not line["numbers"] or PAIR.search(" ".join(line["numbers"])):
                continue  # the answer of a helper or of the surface, or a product of pairs
            result = numbers(line["value"])
            for text, wanted in zip(line["numbers"], result, strict=True):
                largest = max(map(abs, [*numbers(text), 1e-4]))
                assert calculated(text) == pytest.approx(wanted, rel=2e-3, abs=2e-4 * largest), text
                checked += 1
    assert checked >= 4


def test_a_later_part_equals_the_same_steps_of_the_whole():
    model, algorithm, start = MODELS.get("himmelblau"), made("Adam"), np.array([-1.0, 2.0])
    whole = worked_steps(model, algorithm, CURVE, start, 0, 30)
    assert worked_steps(model, algorithm, CURVE, start, 20, 10) == whole[20:]


def run_cells(content, torch=False):
    """What the notebook leaves behind. The picture needs matplotlib, which the app does not."""
    names, printed = {}, []
    names["print"] = lambda *words: printed.append(" ".join(map(str, words)))
    for cell in content["cells"]:
        code = "".join(cell["source"])
        if cell["cell_type"] == "code" and "matplotlib" not in code and "import torch" not in code:
            exec(compile(code, "cell", "exec"), names)  # noqa: S102
    return names, printed


def same_as_page(content, tolerance=1e-6):
    json.dumps(content, allow_nan=False)
    names, printed = run_cells(content)
    assert len(names["page"]) == len(names["walks"])
    for name, (w, cost) in names["page"].items():
        assert names["walks"][name][-1] == pytest.approx(np.array(w), rel=tolerance, abs=tolerance)
        assert names["cost"](np.array(w)) == pytest.approx(cost, rel=1e-9, abs=1e-12)
    return names, printed


@pytest.mark.parametrize("name", [a.name for a in ALGORITHMS])
def test_the_notebook_walks_to_the_same_place(name):
    walkers = [Walker("It", made(name))]
    same_as_page(notebook(MODELS.get("curve_regression"), CURVE, np.array([0.5, 0.3]), 25, walkers))


@pytest.mark.parametrize(
    "kind, given",
    [
        ("linear_regression", {}),
        ("linear_regression", {"loss": "robust", "delta": 0.4, "penalty": 0.2, "penalty_l1": 0.1}),
        ("curve_regression", {"power": 4, "penalty": 0.3}),
        ("logistic_regression", {"weight": 3.0, "penalty": 0.01}),
        *(("neuron", {"activation": a, "shift": 0.3, "offset": -0.2})
          for a in ("tanh", "sigmoid", "relu", "softplus", "sine")),
        ("rosenbrock", {"a": 0.5, "b": 7.0}),
        ("himmelblau", {"a": 9.0}),
        ("styblinski_tang", {"tilt": 3.0}),
    ],
)  # fmt: skip
def test_the_notebook_builds_every_surface(kind, given):
    model = configure(type(MODELS.get(kind)), given)
    data = CLASSES if model.task == "classification" else CURVE
    names, _ = same_as_page(
        notebook(model, data, np.array([0.6, -0.4]), 20, [Walker("A", made("Adam"))])
    )
    for w in np.random.default_rng(0).uniform(-2, 2, (20, 2)):
        assert names["cost"](w) == pytest.approx(model.calculate_cost(data, w), rel=1e-12)
        slope = model.calculate_gradient_at_point(data, w)
        assert names["slope"](w) == pytest.approx(slope, rel=1e-9, abs=1e-12)
        assert names["bend"](w) == pytest.approx(
            model.calculate_hessian(data, w), rel=1e-4, abs=1e-4
        )


WINDOW = Window((-3.0, -3.0), (3.0, 3.0))
OWN = [
    ("a * (w0^2 + w1^2) - b * cos(k * w0) - b * cos(k * w1)", "", {"a": 0.2, "k": 3.0}),
    ("(1 - w0)^2 + a * (w1 - w0^2)^2 / 2 / (1 + w0^2) - -w1", "", {"a": 5.0}),
    ("w1 * tanh(w0 * x + lambda) - e^(-x^2) + pi", "abs(p - y)^1.5 + s", {"lambda": 0.3, "s": 0.1}),
    ("w0 - (w1 - x) - 2^-w0 + max(w0, w1) * min(x, 0)", "softplus(p) - y * p", {}),
]


@pytest.mark.parametrize("formula, loss, parameters", OWN)
def test_typed_in_functions_become_python(formula, loss, parameters):
    model = OwnFunction("own_1", formula, loss, parameters, WINDOW)
    walkers = [Walker("Own", made("OwnRule")), Walker("Down", made("GradientDescent"))]
    content = notebook(model, CURVE, np.array([0.6, -0.4]), 8, walkers)
    names, _ = same_as_page(content, tolerance=1e-5)
    for w in np.random.default_rng(0).uniform(-2, 2, (20, 2)):
        assert names["cost"](w) == pytest.approx(model.calculate_cost(CURVE, w), rel=1e-12)


def test_every_function_of_a_formula_becomes_python():
    text = " + ".join(f"{name}(w0^2 / 9 + 0.5)" for name in FUNCTIONS)
    model = OwnFunction("own_2", text, "", {}, WINDOW)
    content = notebook(model, CURVE, np.array([0.6, -0.4]), 3, [Walker("A", made("Adam"))])
    same_as_page(content, tolerance=1e-5)


@pytest.mark.parametrize("plan", PLANS)
def test_every_plan_of_the_rate_is_in_the_notebook(plan):
    walkers = [Walker("A", made("Adam", schedule=plan, span=30)), Walker("B", made("Adam"))]
    same_as_page(notebook(MODELS.get("himmelblau"), CURVE, np.array([-1.0, 2.0]), 40, walkers))


def test_two_rules_and_many_rows():
    data = DataService().generate("curve", samples=3000, seed=2)
    walkers = [Walker("1", made("OwnRule")), Walker("2", made("OwnRule", rule="w = w - rate g")),
               Walker('A "quoted" name', made("StochasticGradientDescent"))]  # fmt: skip
    content = notebook(MODELS.get("curve_regression"), data, np.array([0.5, 0.3]), 25, walkers)
    names, printed = same_as_page(content)
    assert len(names["x"]) == 3000 and len(printed) == 6


def test_over_http(post):
    names = {"model": "himmelblau", "data_id": "default_data", "start": [-1, 2]}
    answer = post("/worked_steps", **names, algorithm="Momentum", hyperparameters={}, count=3)
    assert answer["can_show"] and len(answer["steps"]) == 3
    assert answer["steps"][0][0]["numbers"] == ["slope at (−1, 2)"]
    assert answer["steps"][0][0]["value"] == "(24, −48)"
    assert not post("/worked_steps", **names, algorithm="CMAES")["can_show"]
    one = {"algorithm": "Adam", "hyperparameters": {}, "name": "Adam"}
    same_as_page(post("/notebook", **names, max_steps=30, walkers=[one, one]))


@pytest.mark.parametrize("walkers", [None, [], [1], [{"algorithm": "Adam"}] * 4])
def test_wrong_walkers_are_refused(client, walkers):
    body = {"model": "himmelblau", "data_id": "default_data", "start": [1, 2], "walkers": walkers}
    assert client.post("/notebook", json=body).status_code == 400
