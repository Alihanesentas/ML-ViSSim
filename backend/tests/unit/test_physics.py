"""Networks with and without physics: the loss, its slopes, the training, and who is right."""

import json

import numpy as np
import pytest
from scipy.optimize import brentq, minimize
from water_in_soil import LOAM, Gardner, VanGenuchten
from water_in_soil import solve as soil_water

from core.errors import InvalidInput
from services.equations import reference
from services.equations.notation import defined, read_known
from services.physics.comparing import (
    METHODS,
    PARTS,
    SMALL,
    Stopping,
    carefully,
    compare,
    experiment,
    frames,
    methods_of,
    weights_of,
)
from services.physics.loss import Equations, Loss, Series, Term, alike, padded
from services.physics.measuring import Measured, Split, make
from services.physics.network import Network, Scales
from services.physics.plan import Choices, Plan, told, truth_of
from services.physics.training import ALGORITHMS, train

SPRING = "u'' + 0.6u' + 4u = 0\nu(0) = 1\nu'(0) = 0"
W = 3.91**0.5


def spring(t):
    return np.exp(-0.3 * t) * (np.cos(W * t) + 0.3 / W * np.sin(W * t))


def planned(text, spans, until, gap=None, count=12, noise=0.05, world="", seeds=(0,), **more):
    """A plan with suggested weights, its truth, and measurements for every seed."""
    sought = more.pop("sought", {})
    own = told(text, spans)
    truth = truth_of(world, own, own.numbers()) if world else own.solved()
    by = "t" if "t" in own.law.variables else own.law.variables[0]
    split = Split(by, next(low for n, low, _ in own.spans if n == by), until, gap)
    choices, terms = Choices(**more), own.terms()
    plan = Plan(own, terms, sought, tuple(sought), choices, split)
    seen = [make(truth, plan.measured, own.spans, split, count, noise, 0, s) for s in seeds]
    weights = plan.suggested(seen[0])
    terms = [Term(t.name, t.text, w, t.points) for t, w in zip(terms, weights, strict=True)]
    return Plan(own, terms, sought, tuple(sought), choices, split), truth, seen


# ---- The slopes of a network and of the loss


@pytest.mark.parametrize("layers", [1, 2, 3])
def test_the_slopes_of_a_network_are_those_of_differences(layers):
    network = Network(2, 6, layers, 2)
    scales = Scales(
        np.array([-1.0, 0]), np.array([3.0, 2]), np.ones((1, 1, 2)), 2 * np.ones((1, 1, 2))
    )
    theta = np.stack([network.start(seed) for seed in (0, 1)])
    x = np.random.default_rng(0).uniform([-1, 0], [3, 2], (1, 7, 2))
    some = [(0, 0), (1, 0), (0, 2), (2, 1), (4, 0)]
    found, _back = network.forward(theta, x, frozenset(some), scales)

    def values(orders, moved):
        return network.forward(theta, moved, frozenset([orders]), scales)[0][orders]

    # Every slope is the difference quotient of the one below it.
    for orders, by in [((1, 0), 0), ((0, 2), 1), ((2, 1), 1), ((2, 1), 0), ((4, 0), 0)]:
        below = tuple(n - (k == by) for k, n in enumerate(orders))
        step = 1e-5 * np.eye(2)[by]
        about = (values(below, x + step) - values(below, x - step)) / 2e-5
        assert found[orders] == pytest.approx(about, rel=1e-6, abs=1e-6)


@pytest.fixture(params=[1, 2])
def loss(request):
    """Three networks for everything a term may hold: coefficients, a series, a delay, a sum."""
    known, _ = defined(["K(u) = k*exp(0.3*u)", "W = u_x + x*v"])
    equations = Equations(
        ["u", "v"], [("x", -1, 3), ("t", 0, 2)], read_known(known, ["u", "v"], ["x", "t"]),
        {"k": 0.7, "c": 2.0}, ["c"], {"q": Series("t", np.linspace(0, 2, 5), np.arange(5.0))},
        ("yu", "yv"),
    )  # fmt: skip
    reads = [
        equations.read(Term(name, text, 1, 1))
        for name, text in [
            ("law", "u_t = diff(K(u)*u_x, x) + q*W"),
            ("start", "u(x, 0) = sin(x) + c"),
            ("data", "u = yu"),
            ("odd", "v_xxt = u(x, t-1)*c + int(s, -1, x, u(s, t))/9"),
        ]
    ]
    assert [one.kind for one in reads] == ["law", "condition", "measured", "law"]
    chance = np.random.default_rng(0)

    def measured(count):
        return {"x": chance.uniform(-1, 3, count), "t": chance.uniform(0, 2, count)} | {
            "yu": chance.normal(size=count)
        }

    rows = [
        padded([measured(4), measured(6), measured(9)])
        if one.kind == "measured"
        else alike(equations.with_series(equations.points(one, 13, 0)))
        for one in reads
    ]
    scales = Scales(
        np.array([-1.0, 0]), np.array([3.0, 2]), np.array([[[1.0, 0.5]]]), np.array([[[2.0, 3.0]]])
    )
    weights = chance.uniform(0.5, 5, (3, 4))
    network = Network(2, 5, request.param, 2)
    return Loss(equations, network, scales, reads, rows, weights, np.array([0.1, 0, 0.4]))


def test_the_slope_of_the_loss_is_that_of_differences(loss):
    theta = loss.start([0, 1, 2])
    _value, slope = loss.value_and_slope(theta)
    about = np.zeros_like(slope)
    for k in range(theta.shape[1]):
        step = 1e-6 * np.eye(theta.shape[1])[k]
        about[:, k] = (loss.value(theta + step) - loss.value(theta - step)) / 2e-6
    assert slope == pytest.approx(about, rel=1e-5, abs=1e-6 * np.abs(slope).max())
    # The way of Gauss and Newton gets there from every single difference.
    off, moves = loss.differences(theta)
    assert (off**2).sum(axis=1) == pytest.approx(loss.value(theta))
    assert 2 * np.einsum("ijk,ij->ik", moves, off) == pytest.approx(slope, abs=1e-9)


def test_the_parts_add_up_to_the_loss(loss):
    theta = loss.start([0, 1, 2])
    parts = loss.parts(theta)
    counts = np.column_stack([loss.weights, loss.small])
    assert (parts * counts).sum(axis=1) == pytest.approx(loss.value(theta), rel=1e-12)
    assert loss.value_and_slope(theta)[0] == pytest.approx(loss.value(theta), rel=1e-12)
    # A pull is the length of the slope of one part.
    pulls = loss.pulls(theta)
    for k in range(4):
        only = np.zeros((3, 4))
        only[:, k] = loss.weights[:, k]
        alone = Loss(
            loss.equations, loss.network, loss.scales, loss.reads, loss.rows, only, np.zeros(3)
        )
        slope = alone.value_and_slope(theta)[1]
        assert pulls[:, k] == pytest.approx(np.linalg.norm(slope, axis=1))


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_a_network_learns_the_same_alone_and_among_others(algorithm):
    plan, _truth, seen = planned(SPRING, [("t", 0, 6)], 4, seeds=(0, 1, 2))
    weights = np.tile(weights_of(plan, "physics"), (3, 1))
    loss = plan.loss(plan.rows(seen, [0, 1, 2]), plan.scales(seen), weights, np.zeros(3))
    start = loss.start([0, 1, 2])
    # Gauss-Newton makes the last digit of a sum ten times larger in every step or two.
    steps = 6 if algorithm == "Gauss-Newton" else 25
    together = train(loss, start, steps, algorithm)
    alone = train(loss.take(np.array([1])), start[1:2], steps, algorithm)
    assert together.theta[1] == pytest.approx(alone.theta[0], rel=1e-7, abs=1e-9)
    assert (together.value < loss.value(start)).all()


def test_l_bfgs_is_as_good_as_that_of_scipy():
    plan, _truth, seen = planned(SPRING, [("t", 0, 6)], 4)
    weights = weights_of(plan, "physics")[None]
    loss = plan.loss(plan.rows(seen, [0]), plan.scales(seen), weights, np.zeros(1))
    start = loss.start([0])

    def one(w):
        value, slope = loss.value_and_slope(w[None])
        return value[0], slope[0]

    theirs = minimize(
        one, start[0], jac=True, method="L-BFGS-B", options={"maxiter": 50, "maxcor": 20}
    )
    # After hundreds of steps the smallest rounding decides who is ahead, by a factor of up to 2.
    assert train(loss, start, 50).value[0] < 1.2 * theirs.fun


# ---- Who is right


def test_all_methods_begin_with_the_same_network_and_learn_from_the_same_rows():
    plan, truth, seen = planned(SPRING, [("t", 0, 6)], 3.5, (1.2, 2.2), steps=5)
    found = compare(plan, truth, seen[0], "u")
    assert found["methods"] == [*METHODS]
    assert (found["start"] == found["start"][0]).all()
    # Before the first step they all say the same and are equally wrong.
    assert (found["guesses"][0] == found["guesses"][0][0]).all()
    assert all(len({*map(float, some)}) == 1 for some in found["off"][0]["truth"])
    kinds = plan.kinds()
    for k, name in enumerate(found["methods"]):
        used = {kind for kind, much in zip(kinds, found["weights"][k], strict=True) if much}
        assert used == {
            "plain": {"measured"}, "regular": {"measured"}, "conditions": {"measured", "condition"},
            "physics": {"measured", "condition", "law"}, "only": {"condition", "law"},
        }[name]  # fmt: skip
    # Nothing that is held back is learned from.
    times = seen[0].seen["u"]["t"]
    assert times.max() <= 3.5 and not ((times > 1.2) & (times < 2.2)).any()


def middle(found, method, region):
    return np.median([one["truth"][region] for one in found[method]["off"]])


def test_the_right_equation_helps_most_where_nothing_was_measured():
    seeds = (0, 1, 2, 3, 4)
    plan, truth, seen = planned(SPRING, [("t", 0, 6)], 3.5, (1.2, 2.2), seeds=seeds)
    found = experiment(plan, truth, seen, seeds, "u")
    assert middle(found, "physics", 0) < middle(found, "regular", 0)
    for region in (1, 2):
        # Networks without the equation get every chance: a punishment chosen on their own rows.
        best = min(middle(found, one, region) for one in ("plain", "regular", "simple"))
        assert middle(found, "physics", region) < best / 3
    # Whoever knows the equation for certain needs no network.
    assert middle(found, "solver", 2) < 1e-6


def test_a_wrong_equation_does_harm_and_with_many_measurements_nothing_is_left_to_gain():
    seeds = (0, 1, 2)
    wrong = "u'' + 0.3u' + 4u = 0\nu(0) = 1\nu'(0) = 0"
    true = "u'' + 0.6u' + 6u = 0\nu(0) = 1\nu'(0) = 0"
    plan, truth, seen = planned(wrong, [("t", 0, 6)], 3.5, count=100, world=true, seeds=seeds)
    found = experiment(plan, truth, seen, seeds, "u", ("plain", "physics"))
    assert middle(found, "physics", 0) > 3 * middle(found, "plain", 0)
    # The weight of the equation decides how much harm it does.
    light = experiment(plan, truth, seen, seeds, "u", ("physics",), factor=1e-6)
    assert middle(light, "physics", 0) < middle(found, "physics", 0) / 3


def test_a_network_that_stops_keeps_what_it_was():
    stopping = Stopping({1: 2})
    steps = [np.array([[k], [10.0 + k]]) for k in range(5)]
    kept = [stopping(k, theta) for k, theta in enumerate(steps)]
    assert [float(one[1, 0]) for one in kept] == [10, 11, 12, 12, 12]
    assert [float(one[0, 0]) for one in kept] == [0, 1, 2, 3, 4]
    # The training goes on with its own numbers.
    assert float(steps[4][1, 0]) == 14


def test_the_careful_network_chooses_by_guessing_what_it_leaves_out():
    """Its choice again, with one network after the other instead of all at once.

    It is not said that it wins. In a long training rounding decides about single results, and
    where the plain one happens to stop in time, the careful one can be worse.
    """
    seeds, steps = [0, 1], 30
    plan, _truth, seen = planned(SPRING, [("t", 0, 6)], 3.5, seeds=seeds, steps=steps)
    chosen = carefully(plan, seen, seeds)
    data = [one for one in plan.terms if one.name == "Measurements"]
    alone = Plan(plan.own, data, {}, (), plan.choices, plan.split)
    for k, seed in enumerate(seeds):
        rows, off = seen[k].seen["u"], {}
        order = np.random.default_rng([seed, 5]).permutation(rows["value"].size)
        for much in SMALL:
            for part in range(PARTS):
                out = np.isin(np.arange(order.size), order[part::PARTS])
                some = Measured({"u": {n: v[~out] for n, v in rows.items()}}, {})
                left = {n: v[out] for n, v in rows.items()}
                weights = weights_of(alone, "plain")[None]
                loss = alone.loss(
                    alone.rows([some], [seed]), plan.scales([some]), weights, np.array([much])
                )

                def onstep(step, theta, loss=loss, left=left, much=much, off=off):
                    wrong = loss.predict(theta, left)[0, :, 0] - left["value"]
                    off[much, step] = off.get((much, step), 0) + (wrong**2).sum()

                train(loss, loss.start([seed]), steps, onstep=onstep)
        best = min(value for (_much, step), value in off.items() if step in frames(steps))
        assert off[chosen.small[k], chosen.stops[k]] == pytest.approx(best, rel=1e-6)


def test_the_careful_network_sees_nothing_of_what_judges_it():
    plan, truth, seen = planned(SPRING, [("t", 0, 6)], 3.5, seeds=(0, 1), steps=30)
    chosen = carefully(plan, seen, [0, 1])
    found = experiment(plan, truth, seen, (0, 1), "u", ("plain", "regular"))["regular"]
    assert (found["small"] == chosen.small).all() and (found["stops"] == chosen.stops).all()
    # Other numbers held back change nothing of what it chooses.
    for one in seen:
        assert one.held["u"]["value"].size
        one.held["u"]["value"][:] = 1e3
    again = carefully(plan, seen, [0, 1])
    assert (chosen.small == again.small).all() and (chosen.stops == again.stops).all()


def test_an_unknown_number_is_found_from_measurements():
    text = "u'' + k u' + s u = 0\nk = 0.6\ns = 4\nu(0) = 1\nu'(0) = 0"
    sought = {"k": 1.0, "s": 2.0}
    plan, truth, seen = planned(text, [("t", 0, 6)], 6, count=40, noise=0.02, sought=sought)
    found = compare(plan, truth, seen[0], "u")
    k = found["methods"].index("physics")
    assert found["numbers"][0, k] == pytest.approx([1, 2])
    assert found["numbers"][-1, k] == pytest.approx([0.6, 4], rel=0.05)


def test_what_nobody_measured_can_be_known_from_the_equations():
    text = "u' = u - u v\nv' = u v - v\nu(0) = 1.5\nv(0) = 0.5"
    own = told(text, [("t", 0, 6)])
    terms = [one for one in own.terms() if one.text != "v = yv"]
    truth, split = own.solved(), Split("t", 0, 4)
    seen = [make(truth, ["u"], own.spans, split, 15, 0.05, 0, seed) for seed in (0, 1, 2)]
    plan = Plan(own, terms, {}, (), Choices(), split)
    weights = plan.suggested(seen[0])
    terms = [Term(t.name, t.text, w, t.points) for t, w in zip(terms, weights, strict=True)]
    plan = Plan(own, terms, {}, (), Choices(), split)
    found = experiment(plan, truth, seen, (0, 1, 2), "v")
    assert middle(found, "physics", 0) < 0.05 < 0.5 < middle(found, "plain", 0)
    assert "simple" not in found


def test_methods_that_are_the_same_are_shown_once():
    plan, *_ = planned(SPRING, [("t", 0, 6)], 4)
    assert methods_of(plan) == [*METHODS]
    data = [one for one in plan.terms if one.name == "Measurements"]
    assert methods_of(Plan(plan.own, data, {}, (), Choices(), plan.split)) == ["plain", "regular"]
    law = [one for one in plan.terms if one.name == "Equation"]
    assert methods_of(Plan(plan.own, data + law, {}, (), Choices(), plan.split)) == [
        "plain", "regular", "physics", "only",
    ]  # fmt: skip


# ---- A hard equation: water in soil, with a solver of its own that no part of the app has seen


def soaked(x, t, soil, before, after, depth):
    """Srivastava and Yeh, Water Resources Research 27 (1991): rain on soil above ground water.

    With exponential curves the equation is linear in the conductivity, and a series solves it.
    """
    a = soil.a
    slow = a * (soil.full - soil.dry) / soil.fast
    halves = [(k + np.array([-0.5, 0.5])) * np.pi / depth for k in range(1, 200)]
    waves = [
        brentq(lambda m: a * np.sin(m * depth) / 2 + m * np.cos(m * depth), low + 1e-9, high - 1e-9)
        for low, high in halves
    ]
    fine = (np.arange(20000) + 0.5) * depth / 20000
    rest = (before - after) * (1 - np.exp(-a * (depth - fine))) * np.exp(-a * fine / 2)
    flow = after + (soil.fast - after) * np.exp(-a * (depth - x))
    for m in waves:
        wave = np.sin(m * (depth - fine))
        much = (rest * wave).sum() / (wave * wave).sum()
        fades = np.exp(-(m * m + a * a / 4) * t / slow)
        flow = flow + np.exp(a * x / 2) * much * np.sin(m * (depth - x)) * fades
    return np.log(flow / soil.fast) / a


GARDNER = Gardner(0.08, 0.43, 2.0, 0.25)
FIRST = "log((q0 + (fast - q0)*exp(-a*(1 - x)))/fast)/a"


def test_the_yardstick_loses_no_water_and_comes_to_the_published_solution():
    off = []
    for cells, steps in ((25, 50), (50, 200), (100, 800)):
        x, _t, heads, lost = soil_water(
            GARDNER,
            lambda x: soaked(x, 1e9, GARDNER, 0.01, 0.01, 1.0),
            1.0, 1.0, lambda t: 0.1, below=0.0, cells=cells, steps=steps,
        )  # fmt: skip
        assert lost < 1e-10
        off.append(np.abs(heads[steps // 2] - soaked(x, 0.5, GARDNER, 0.01, 0.1, 1.0)).max())
    # Half the cells and a quarter of the time: a quarter of the error.
    assert off[-1] < 2e-4
    assert off[0] / off[1] == pytest.approx(4, rel=0.1) and off[1] / off[2] == pytest.approx(
        4, rel=0.1
    )


def test_a_typed_in_flow_through_an_edge_has_the_published_solution():
    known, _ = defined(["W(u) = dry + (full - dry) exp(a u)", "K(u) = fast exp(a u)"])
    numbers = {"dry": 0.08, "full": 0.43, "a": 2.0, "fast": 0.25, "q0": 0.01, "q1": 0.1}
    texts = [
        "diff(W(u), t) = diff(K(u) (u_x - 1), x)", "-K(u(0,t)) (u_x(0,t) - 1) = q1",
        "u(1, t) = 0", f"u(x, 0) = {FIRST}",
    ]  # fmt: skip
    trees = read_known(known, ["u"], ["x", "t"])
    found = reference.solve(texts, ["u"], [("x", 0, 1), ("t", 0, 1)], numbers, trees)["u"]
    x = np.linspace(0, 1, 50)
    for t in (0.5, 1.0):
        right = soaked(x, t, GARDNER, 0.01, 0.1, 1.0)
        assert found({"x": x, "t": np.full(50, t)}) == pytest.approx(right, abs=1e-4)


LOAMY = """dry = 0.078
full = 0.43
a = 3.6
n = 1.56
fast = 0.2496
wet(u) = (1 + (a*abs(u))^n)^(1/n - 1)
W(u) = dry + (full - dry) wet(u)
K(u) = fast sqrt(wet(u)) (1 - (1 - wet(u)^(n/(n - 1)))^(1 - 1/n))^2
q = {rain}
S = 0.01 exp(-x/0.2)/(1 + (u/5)^2)
diff(W(u), t) = diff(K(u) (u_x - 1), x) - S
-K(u(0,t)) (u_x(0,t) - 1) = q
u_x({deep},t) = 0
u(x,0) = -2"""


def test_typed_in_water_in_loam_agrees_with_the_yardstick():
    soil = VanGenuchten(**LOAM)
    x, _t, heads, lost = soil_water(
        soil, lambda x: -2.0, 1.0, 4.0,
        lambda t: 0.02 * np.exp(-(((t - 1) / 0.25) ** 2)) - 0.001,
        lambda x, t, h: 0.01 * np.exp(-x / 0.2) / (1 + (h / 5) ** 2),
        cells=200, steps=4000,
    )  # fmt: skip
    assert lost < 1e-10
    text = LOAMY.format(rain="0.02 exp(-((t - 1)/0.25)^2) - 0.001", deep=1)
    found = told(text, [("x", 0, 1), ("t", 0, 4)]).solved()["u"]
    for k in range(41):
        ours = soil.theta(found({"x": x, "t": np.full(x.size, k / 10)}))
        # The water content runs from 0.18 to 0.29 here.
        assert ours == pytest.approx(soil.theta(heads[100 * k]), abs=5e-3)


def test_networks_learn_water_in_soil_through_the_general_way():
    """No line of the app knows this equation. Slow rain works. A sharp storm is learned badly."""
    text = LOAMY.format(rain="0.008 (1 + sin(2 t - 1))", deep=0.5)
    plan, truth, seen = planned(
        text, [("x", 0, 0.5), ("t", 0, 4)], 2.5, (1.0, 1.6), 24,
        seeds=(0, 1), layers=2, steps=100, algorithm="Gauss-Newton",
    )  # fmt: skip
    found = experiment(plan, truth, seen, (0, 1), "u", ("plain", "physics"))
    for region in (0, 1, 2):
        assert middle(found, "physics", region) < middle(found, "plain", region) / 3


# ---- What cannot be done, and why


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ("u' = -u\nK(u) = K(u) + 1\nu' = K(u)", "uses itself"),
        ("K(u, v) = u v\nu' = K(u)", "takes 2 values"),
        ("K(u) = u\nK(u) = 2u\nu' = K(u)", "Two lines"),
        ("sin(u) = u\nu' = -u", "already has a meaning"),
    ],
)
def test_own_functions_that_make_no_sense(text, why):
    with pytest.raises(InvalidInput, match=why):
        told(text, ()).terms()


def test_what_a_term_cannot_be():
    series = {"q": Series("t", np.arange(3.0), np.arange(3.0))}
    equations = Equations(["u"], [("t", 0, 5)], {}, {"T": 2.0}, ["T"], series)
    for text, why in [
        ("u' = z", "z, which has no value"), ("3 = 4", "does not use u"),
        ("u(T) = 0", "cannot be a position"), ("u(9) = 0", "t runs from 0 to 5"),
        ("diff(q u, t) = 0", "comes from a table"), ("u''''' = 0", "above the order"),
        ("u(u) = 1", None),
    ]:  # fmt: skip
        if why is None:
            continue
        with pytest.raises(InvalidInput, match=why):
            one = equations.read(Term("one", text, 1, 5))
            equations.points(one, 5, 0)


# ---- The interface

SHORT = {
    "text": "u'' + k u' + 4u = 0\nk = 0.6",
    "columns": [{"name": "t", "low": 0, "high": 6}],
    "data": {"count": 12, "until": 3.5, "gap": [1.2, 2.2]},
    "network": {"steps": 40},
}


HUGE = {"steps": 3000, "neurons": 40, "layers": 3, "algorithm": "Gauss-Newton"}


def with_terms(post, body):
    made = post("/set_up_physics", **body)
    keep = ("name", "equation", "weight", "points")
    return made, body | {"terms": [{k: one[k] for k in keep} for one in made["terms"]]}


def test_the_page_gets_a_loss_from_the_text(post):
    made, body = with_terms(post, SHORT)
    assert [one["kind"] for one in made["terms"]] == ["law", "condition", "condition", "measured"]
    assert made["terms"][2]["equation"] == "u'(0) = 0" and made["added"] == 2
    assert made["numbers"] == {"k": 0.6}
    found = post("/compare_physics", **body)
    for one in found["methods"]:
        assert len(one["parts"]) == len(found["frames"]) == len(one["off"])
        assert len(one["parts"][0]) == len(body["terms"]) + 1
    assert found["frames"][0] == 0 and found["frames"][-1] == 40
    assert found["others"]["solver"]["truth"] == [0, 0, 0] and len(found["truth"]) == 241
    # Any number of terms, with any names: here one more law, and no start.
    more = [
        *body["terms"][::3],
        {"name": "Never above 1", "equation": "max(u, 1) = 1", "weight": 3},
    ]
    found = post("/compare_physics", **body | {"terms": more})
    assert found["kinds"] == ["law", "measured", "law"]


def test_an_experiment_is_the_same_twice_and_other_seeds_are_others(post):
    _made, body = with_terms(post, SHORT)
    ask = body | {"axis": "count", "value": 8, "repeats": 2}
    first = post("/measure_physics", **ask)
    assert first == post("/measure_physics", **ask)
    assert first["seeds"] == [0, 1] and first["counts"] == [8, 8]
    offs = first["methods"]["physics"]["off"]
    assert offs[0] != offs[1] and all(len(one["truth"]) == 3 for one in offs)
    # The second one alone, which is what a page does that asks for more.
    alone = post("/measure_physics", **ask | {"first": 1, "repeats": 1})
    assert alone["methods"]["simple"]["off"][0] == first["methods"]["simple"]["off"][1]
    for axis, value, more in [
        ("noise", 0.2, {}),
        ("weight", 10, {}),
        ("number", 1.5, {"number": "k"}),
    ]:
        found = post(
            "/measure_physics", **ask | more | {"axis": axis, "value": value, "only": ["physics"]}
        )
        assert [*found["methods"]] == ["physics"]


def test_a_table_brings_measurements_and_a_push_from_outside(post):
    time = np.linspace(0, 10, 120)
    push = np.sin(time)
    # u' = -0.5 u + sin(t) from u(0) = 1
    right = (0.4 * np.sin(time) - 0.8 * np.cos(time)) + 1.8 * np.exp(-0.5 * time)
    lines = enumerate(zip(time, right, push, strict=True))
    cells = [f"{a:.4f},{'' if k % 4 else round(b, 5)},{c:.5f}" for k, (a, b, c) in lines]
    content = "\n".join(["Hours,Level,Inflow", *cells])
    assert [one["count"] for one in post("/read_physics_table", content=content)["columns"]] == [
        120,
        30,
        120,
    ]
    body = {
        "text": "u' = -k u + q\nk = 0.2",
        "sought": {"k": 0.2},
        "data": {"kind": "table", "content": content, "until": 6,
                 "roles": {"t": "Hours", "u": "Level", "q": "Inflow"}},
        "network": {"steps": 300},
    }  # fmt: skip
    made, body = with_terms(post, body)
    # Nobody has said how it begins, and with a table nothing is made up.
    assert [one["kind"] for one in made["terms"]] == ["law", "measured"]
    assert made["driven"] == {"q": "t"} and made["columns"] == [{"name": "t", "low": 0, "high": 10}]
    found = post("/compare_physics", **body)
    ends = {one["name"]: one for one in found["methods"]}
    assert ends["physics"]["numbers"][-1][0] == pytest.approx(0.5, abs=0.02)
    assert ends["physics"]["off"][-1]["held"][2] < 0.05 < ends["plain"]["off"][-1]["held"][2]
    assert found["truth"] is None and found["sought"]["k"]["true"] is None


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"text": "u + 1 = 2"}, "no derivative"),
        ({"data": {"until": 9}}, "have to end between"),
        ({"data": {"until": 3, "gap": [2, 5]}}, "gap in t has to lie"),
        ({"data": {"kind": "table", "content": "a,b\n" + "1,2\n" * 9}}, "Choose the column"),
        ({"sought": {"z": 1}}, "no parameter z"),
        ({"world": "v' = -v"}, "do not say what u is"),
        ({"text": "u' = u^2\nu(0) = 1"}, "Type the true solution"),
        ({"network": HUGE}, "too much work"),
        ({"terms": [{"name": "Odd", "equation": "u = ", "weight": 1}]}, "Odd"),
    ],
)  # fmt: skip
def test_what_cannot_be_done_says_why(client, change, why):
    answer = client.post("/compare_physics", json=SHORT | change)
    assert answer.status_code == 400 and why in answer.get_json()["error"]


def test_the_rows_of_a_table_count_as_work_too(client):
    """Every network calculates them in every step, also those that guess left-out ones."""
    content = "t,u\n" + "\n".join(f"{k / 1000},{np.exp(-k / 1000)}" for k in range(4900))
    data = {"kind": "table", "content": content, "roles": {"t": "t", "u": "u"}, "share": 0}
    network = {"neurons": 24, "layers": 2, "steps": 1000}
    some = {"text": "u' = -u", "network": network}
    few = client.post("/set_up_physics", json=some | {"data": data}).get_json()
    terms = [{k: t[k] for k in ("name", "equation", "weight", "points")} for t in few["terms"]]
    answer = client.post("/compare_physics", json=some | {"data": data, "terms": terms})
    assert answer.status_code == 400 and "too much work" in answer.get_json()["error"]


def test_a_true_solution_can_be_typed_in(post):
    body = SHORT | {"world": "u = a exp(-t)\na = 2"}
    found = post("/compare_physics", **with_terms(post, body)[1])
    t = np.array(found["axes"][0]["values"])
    assert found["truth"] == pytest.approx(2 * np.exp(-t))
    json.dumps(found, allow_nan=False)
