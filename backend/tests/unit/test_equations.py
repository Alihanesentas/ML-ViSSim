"""Typed-in differential equations: how they are read, what is made of them, their solution."""

from base64 import b64decode

import numpy as np
import pytest

from app import create_app
from core.errors import InvalidInput
from core.graph import Graph, Program
from services.equations.reference import NoReference, solve
from services.equations.set_up import set_up
from services.playground.own_model import Formulas


def texts(text, **more):
    return [one["text"].replace(" ", "") for one in set_up(text, **more)["equations"]]


@pytest.mark.parametrize(
    "text",
    ["u'' + 0.6u' = 0", "u″ + 0.6u′ = 0", "d²u/dt² + 0.6 du/dt = 0", "d^2u/dt^2 + 0.6du/dt = 0",
     "∂²u/∂t² + 0.6 ∂u/∂t = 0", "u_tt + 0.6u_t = 0", "diff(diff(u, t), t) + 0.6*diff(u, t) = 0"],
)  # fmt: skip
def test_every_way_to_write_a_slope_means_the_same(text):
    law, *conditions = texts(text)
    assert law.replace("*", "") == "diff(diff(u,t),t)+0.6diff(u,t)=0"
    assert conditions == ["at(u,t,0)=1", "at(diff(u,t),t,0)=0"]


def test_every_order_brings_a_condition():
    assert texts("u_t = u_xx")[1:] == ["at(u,x,0)=0", "at(u,x,1)=0", "at(u,t,0)=sin(pi*x)"]
    assert len(texts("u_tt = u_xx")) == 5
    assert len(texts("u_xx + u_zz = 1")) == 5
    assert len(texts("u'''' = 1")) == 5
    # What a law carries along comes in at one edge alone, and there it has to be given.
    assert texts("u_t = -u_x")[1:] == ["at(u,x,0)=0", "at(u,t,0)=sin(pi*x)"]
    assert texts("u_t = u_x")[1:] == ["at(u,x,1)=0", "at(u,t,0)=sin(pi*x)"]
    assert texts("u_t = c u_x; c = -2")[1] == "at(u,x,0)=0"


def test_typed_in_conditions_are_kept_and_only_the_missing_ones_are_added():
    assert texts("u'' = u; u'(0) = 2")[1:] == ["at(diff(u,t),t,0)=2", "at(u,t,0)=1"]
    assert texts("u'' = u; u(0) = 2; u(3) = 1")[1:] == ["at(u,t,0)=2", "at(u,t,3)=1"]
    assert texts("u_t = u_xx; u(x,0) = x(1-x)")[1] == "at(u,t,0)=x(1-x)"
    # A product is not a place.
    assert texts("u' = 2u(1 - u)")[0] == "diff(u,t)=2u*(1-u)"


def test_names_with_another_meaning_are_replaced():
    made = set_up("x' = a x - x y; y' = x y - y; a = 3")
    assert made["unknowns"] == ["u", "v"] and made["constants"] == {"a": 3} == {
        name: made["weights"][name] for name in made["fixed"]
    }
    assert len(made["notes"]) == 2
    assert [one["name"] for one in set_up("u_xx + u_yy = 0")["columns"]] == ["x", "z"]


@pytest.mark.parametrize("layers", [1, 2])
@pytest.mark.parametrize(
    "text",
    ["u' = -k u", "u_t = u_xx + u(1-u)", "x' = a x - b x y; y' = d x y - c y", "i_t = i_xx",
     "h'' = -g", "θ'' + sin(θ) = 0", "p' = -p", "u_t = c u_xx + b"],
)  # fmt: skip
def test_the_network_fits_its_equations_and_its_weights(text, layers):
    made = set_up(text, neurons=5, layers=layers)
    names = tuple(one["name"] for one in made["columns"])
    equations = tuple((one["text"], one["weight"]) for one in made["equations"])
    formulas = Formulas(made["formula"], "", names, equations=equations)
    assert {*formulas.weights} == {*made["weights"]}
    assert formulas.unknowns[-len(made["unknowns"]) :] == tuple(made["unknowns"])


@pytest.mark.parametrize(
    ("text", "why"),
    [("u + 3 = 0", "no derivative"), ("u'(0) = 1", "only conditions"), ("u'' = ", "empty"),
     ("d²u/dt = 1", "different orders"), ("u' = 1 = 2", "more than one ="), ("u' = (1", "read"),
     ("u_xxxxx = 1", "order"), ("u_t + u' = 0", None), ("u_t = u_xx + u'", "direction")],
)  # fmt: skip
def test_what_cannot_be_read_says_why(text, why):
    if why is None:
        assert set_up(text)
        return
    with pytest.raises(InvalidInput) as refused:
        set_up(text)
    assert why in str(refused.value)


W = 3.91**0.5


@pytest.mark.parametrize(
    ("text", "exact"),
    [
        ("u'' + 0.6u' + 4u = 0",
         lambda t: np.exp(-0.3 * t) * (np.cos(W * t) + 0.3 / W * np.sin(W * t))),
        ("u' = 2u(1-u); u(0) = 0.1", lambda t: 1 / (1 + 9 * np.exp(-2 * t))),
        ("u'' = u; u(0) = 1; u(5) = 0", lambda t: np.sinh(5 - t) / np.sinh(5)),
        ("u' = v; v' = -u; u(0) = 1; v(0) = 0", np.cos),
        ("u_t = 0.2u_xx", lambda x, t: np.exp(-0.2 * np.pi**2 * t) * np.sin(np.pi * x)),
        ("u_t = 0.2u_xx; u_x(0,t) = 0; u_x(1,t) = 0; u(x,0) = cos(pi x)",
         lambda x, t: np.exp(-0.2 * np.pi**2 * t) * np.cos(np.pi * x)),
        ("u_tt = u_xx", lambda x, t: np.cos(np.pi * t) * np.sin(np.pi * x)),
        ("u_xx + u_zz = 0",
         lambda x, z: np.sinh(np.pi * z) / np.sinh(np.pi) * np.sin(np.pi * x)),
    ],
)  # fmt: skip
def test_the_calculated_solution_is_the_exact_one(text, exact):
    made = set_up(text)
    spans = [(one["name"], one["low"], one["high"]) for one in made["columns"]]
    found = solve([one["text"] for one in made["equations"]], made["unknowns"], spans, {})["u"]
    chance = np.random.default_rng(0)
    places = {name: chance.uniform(low, high, 200) for name, low, high in spans}
    assert found(places) == pytest.approx(exact(*places.values()), abs=4e-4)


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ("u' = -u(t - 1)", "another place"),
        ("u' = u^2", "diverges"),
        ("(u')^2 = u", "not linear"),
        ("u' = -k u", "not a fixed number"),
    ],
)
def test_without_a_solution_it_says_why(text, why):
    made = set_up(text)
    spans = [(one["name"], one["low"], one["high"]) for one in made["columns"]]
    with pytest.raises(NoReference, match=why):
        solve([one["text"] for one in made["equations"]], made["unknowns"], spans, {})


def run(text, steps=600, **more):
    client = create_app().test_client()
    made = client.post("/set_up_equation", json={"text": text}).get_json()
    data = {"formula": "", "rows": 150, "noise": 0, "columns": made["columns"]} | more
    walkers = [{"algorithm": "LBFGS", "settings": {"memory": 20}}]
    body = made | {"data": data, "walkers": walkers, "steps": steps}
    return client.post("/run_playground", json=body).get_json()


@pytest.mark.parametrize(
    "text", ["u'' + 0.6u' + 4u = 0", "y' = -2 x y", "x' = x - x y; y' = x y - y"]
)
def test_the_network_finds_the_calculated_solution(text):
    answer = run(text)
    assert answer["no_truth"] is None and answer["truth"]["axes"]
    assert answer["runs"][0]["good"]["value"] < 0.03


def test_numbers_of_a_law_are_found_from_measurements():
    answer = run("u'' + k u' + s u = 0; k = 0.6; s = 4; u = y", 800, noise=0.05)
    ends = answer["through"]
    assert ends["k"] == pytest.approx(0.6, abs=0.1) and ends["s"] == pytest.approx(4, abs=0.15)


def test_one_more_part_of_the_cost_keeps_the_comparison():
    made = set_up("u'' + 4u = 0")
    texts_ = [one["text"] for one in made["equations"]] + ["max(0, u - 1) = 0"]
    found = solve(texts_, ["u"], [("t", 0, 3)], {})["u"]
    assert found({"t": np.array([1.0])}) == pytest.approx(np.cos(2), abs=1e-3)


def run_law(client, text, steps=60, **more):
    made = client.post("/set_up_equation", json={"text": text}).get_json()
    data = {"formula": "", "rows": 60, "noise": 0, "columns": made["columns"]}
    walkers = [{"algorithm": "LBFGS", "settings": {"memory": 20}}]
    body = made | {"data": data, "walkers": walkers, "steps": steps} | more
    return client.post("/run_playground", json=body).get_json()


GROWTH = "u' = 2u(1 - u)\nu(0) = 0.1"


def grown(pieces, client):
    """How far a small network ends from the solution up to t = 5, and the answer."""
    made = client.post("/set_up_equation", json={"text": GROWTH, "neurons": 6}).get_json()
    answer = run_law(client, GROWTH, 500, pieces=pieces, **made)
    return answer["runs"][0]["good"]["value"], answer


def test_a_range_that_grows_frees_a_network_that_is_stuck(client):
    stuck, answer = grown(1, client)
    assert stuck > 0.9 and answer["begins"] == "t" and answer["grown"] is None
    free, answer = grown(5, client)
    assert free < 0.01
    assert [end for _step, end in answer["grown"]] == [1, 2, 3, 4, 5]
    assert [step for step, _end in answer["grown"]] == [0, 62, 125, 188, 250]


@pytest.mark.parametrize(
    "text, begins",
    [
        ("u'' + u = 0", "t"),
        ("u_t = u_xx", "t"),
        ("u' = -a u; a = 2", "t"),
        # Between two ends nothing is known at a beginning alone.
        ("u'' = -1; u(0) = 0; u(1) = 0", None),
        ("u_xx + u_zz = -2", None),
        # Measurements hold the solution everywhere.
        ("u' = -u; u = y", None),
    ],
)
def test_a_range_can_grow_from_a_beginning_alone(client, text, begins):
    answer = run_law(client, text, 4, pieces=3)
    assert answer["begins"] == begins and (answer["grown"] is None) == (begins is None)


def signs(client, formula, text, start):
    """What the law says about a formula that somebody types in as its solution."""
    data = {"formula": "", "rows": 60, "columns": [{"name": "t", "low": 0, "high": 3}]}
    walkers = [{"algorithm": "GradientDescent", "settings": {"learning_rate": 1e-9}}]
    body = {"formula": formula, "equations": [{"text": text, "weight": 1}], "weights": start}
    body |= {"data": data, "walkers": walkers, "steps": 1}
    return client.post("/run_playground", json=body).get_json()["runs"][0]["trust"]


def test_a_law_says_by_how_much_it_is_broken(client):
    growth = "diff(p, t) = 2 p (1 - p)"
    right = signs(client, "1 / (1 + 9 exp(-w t))", growth, {"w": 2})
    assert right["broken"] < 1e-12 and right["signs"] == []
    # cos(3 t) in u'' + 4 u: the terms are 9 and 4 times as large as it, and 5 of it are left.
    wrong = signs(client, "cos(w t)", "diff(diff(p, t), t) + 4 p = 0", {"w": 3})
    assert wrong["broken"] == pytest.approx(5 / 13) and wrong["signs"] == ["law"]
    assert 0 <= wrong["place"]["t"] <= 3
    # Half of the wanted value at the beginning: 0.5 is missing, and the terms are 0.5 and 1.
    late = signs(client, "w cos(2 t)", "at(p, t, 0) = 1", {"w": 0.5})
    assert late["missed"] == pytest.approx(1 / 3) and late["signs"] == ["condition"]
    # Where it stands still says nothing about the size of a mistake.
    assert signs(client, "cos(w t)", "at(diff(p, t), t, 0) = 1", {"w": 2})["missed"] == 0


def checked(client, pieces):
    made = client.post("/set_up_equation", json={"text": GROWTH, "neurons": 6}).get_json()
    data = {"formula": "", "rows": 150, "noise": 0, "columns": made["columns"]}
    walkers = [{"algorithm": "LBFGS", "settings": {"memory": 20}}]
    body = made | {"data": data, "walkers": walkers, "steps": 500, "pieces": pieces}
    body["law"] = {"text": GROWTH, "neurons": 6, "layers": 1}
    answer = client.post("/run_playground", json=body).get_json()
    path = np.frombuffer(b64decode(answer["runs"][0]["path"]), "<f4")
    end = path.reshape(-1, len(answer["learned"]))[-1].tolist()
    body["found"] = dict(zip(answer["learned"], end, strict=True))
    return answer, client.post("/check_equation", json=body)


def test_other_networks_speak_against_one_that_is_stuck(client):
    answer, check = checked(client, 1)
    run, check = answer["runs"][0], check.get_json()
    assert run["good"]["part"] > 0.9 and run["trust"]["signs"] == ["law"]
    assert [one["pieces"] for one in check["others"]] == [1, 1, 5, 5]
    free = [one for one in check["others"] if one["pieces"] == 5]
    assert all(one["against"] and one["cost"] < 1e-6 < check["cost"] for one in free)


def test_nothing_speaks_against_the_right_answer(client):
    answer, check = checked(client, 5)
    run, check = answer["runs"][0], check.get_json()
    assert run["good"]["part"] < 0.01 and run["trust"]["signs"] == []
    # Those that learn it all at once get stuck, but the law does not hold as well for them.
    assert not any(one["against"] for one in check["others"])
    assert max(one["far"] for one in check["others"]) > 0.9


def test_only_a_network_with_equations_can_be_checked(client):
    body = {"formula": "a x", "loss": "(p - y)^2", "data": {"formula": "x"}, "found": {"a": 1}}
    answer = client.post("/check_equation", json=body)
    assert answer.status_code == 400 and "equations" in answer.get_json()["error"]


def test_pieces_are_a_whole_number_up_to_ten(client):
    made = client.post("/set_up_equation", json={"text": GROWTH}).get_json()
    data = {"formula": "", "rows": 60, "columns": made["columns"]}
    walkers = [{"algorithm": "LBFGS", "settings": {}}]
    for wrong in (0, 11, 2.5, "3"):
        body = made | {"data": data, "walkers": walkers, "steps": 3, "pieces": wrong}
        assert client.post("/run_playground", json=body).status_code == 400


def value(steps, values):
    """A list of steps, calculated as the page does it."""
    graph = Graph()
    graph.steps = [tuple(step) for step in steps]
    return Program(graph, len(steps) - 1)(values)


def test_the_parts_of_the_cost_and_of_the_network_add_up(client):
    found = run_law(client, "u'' + 0.6u' + 4u = 0")
    run, inside = found["runs"][0], found["inside"]
    assert np.sum(run["parts"], axis=0) == pytest.approx(run["cost"], rel=1e-9)
    assert inside["kinds"] == ["law", "condition", "condition"]
    # Eight neurons and what is added to all of them.
    assert len(inside["parts"]) == 9
    last = (
        np.frombuffer(b64decode(run["path"]), "<f4").astype(float).reshape(len(run["cost"]), -1)[-1]
    )
    values = dict(zip(found["learned"], last, strict=True)) | {"t": np.linspace(0, 5, 11)}
    parts = sum(value(one, values) for one in inside["parts"])
    whole = value(found["reading"]["program"], values)
    assert parts == pytest.approx(whole, abs=1e-9)
    slopes = {one["text"]: value(one["steps"], values) for one in inside["slopes"]}
    assert [*slopes] == ["u", "diff(u, t)", "diff(diff(u, t), t)"]
    u, first, second = slopes.values()
    assert value(inside["sides"][0], values) == pytest.approx(second + 0.6 * first + 4 * u)


def test_the_pulls_of_the_equations_are_their_slopes(client):
    found = run_law(client, "u' = -u")
    pulls, slope = found["runs"][0]["pulls"], found["runs"][0]["slope"]
    assert pulls["steps"][0] == 0 and pulls["steps"][-1] == len(slope) - 1
    # Together they pull no harder than each for itself.
    assert all(
        slope[k] <= sum(p[i] for p in pulls["each"]) + 1e-9 for i, k in enumerate(pulls["steps"])
    )


def test_a_system_a_measurement_and_an_equation_without_weight(client):
    found = run_law(client, "u' = -k u\nk = 0.5\nu = y", steps=5)
    assert found["inside"]["kinds"][:2] == ["law", "measured"]
    two = run_law(client, "u' = v\nv' = -u", steps=5)
    assert [one["text"] for one in two["inside"]["slopes"]] == [
        "u",
        "diff(u, t)",
        "v",
        "diff(v, t)",
    ]
    equations = [{"text": "diff(u, t) = -u", "weight": 1}, {"text": "at(u, t, 0) = 1", "weight": 0}]
    silent = run_law(client, "u' = -u", steps=5, equations=equations)
    assert set(silent["runs"][0]["parts"][1]) == {None}
    assert silent["runs"][0]["parts"][0] == pytest.approx(silent["runs"][0]["cost"])
