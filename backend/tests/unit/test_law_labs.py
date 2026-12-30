"""The labs that learn a law of nature, against solutions that are known without them."""

import re
from types import SimpleNamespace

import numpy as np
import pytest

from core.errors import InvalidInput
from labs import LABS, astray, energy, family, law


def settings(lab, method, **other):
    one = LABS[lab]
    every = (*one.settings, *one.methods[method].settings)
    usual = {s.name: next(iter(s.options)) if hasattr(s, "options") else s.value for s in every}
    return SimpleNamespace(**{"added": [], "table": None, **usual, **other})


def example(lab, label):
    """The settings and the last frame of an example, and everything before it."""
    one = next(one for one in LABS[lab].examples if one.label == label)
    s = settings(lab, one.method, **one.settings)
    return s, list(LABS[lab].methods[one.method].run(s))


def runge_kutta(slope, state, far, steps):
    """The classical rule of the fourth order. Returns the state at every step."""
    state, h, found = np.array(state, float), far / steps, []
    for k in range(steps + 1):
        found.append(state)
        t = k * h
        a = slope(t, state)
        b = slope(t + h / 2, state + h / 2 * a)
        c = slope(t + h / 2, state + h / 2 * b)
        d = slope(t + h, state + h * c)
        state = state + h / 6 * (a + 2 * b + 2 * c + d)
    return np.array(found)


# ---- When a PINN goes wrong


@pytest.mark.parametrize("law", astray.LAWS)
@pytest.mark.parametrize("far", [2, 6, 20])
def test_the_solutions_are_those_of_runge_kutta(law, far):
    slope, begin = {
        "growth": (lambda _t, u: 2 * u * (1 - u), [0.1]),
        "push": (lambda t, u: 6 * np.exp(-(((t - far / 2) / 0.1) ** 2)) - u, [1]),
        "spring": (lambda _t, u: np.array([u[1], -0.6 * u[1] - 4 * u[0]]), [1, 0]),
    }[law]
    theirs = runge_kutta(slope, begin, far, 1000 * far)[:, 0]
    ours = astray.LAWS[law][1](np.linspace(0, far, 1000 * far + 1), far)
    assert np.abs(ours - theirs).max() < 1e-8


def test_the_error_and_the_costs_are_those_of_the_curve_in_bold():
    s, frames = example("astray", "A push that nobody sees")
    lines = [one for one in frames[-1].layers if one["kind"] == "lines"]
    wide = max(lines, key=lambda one: one["width"])["paths"][0]
    bold = next(one for one in lines if one["width"] == 2.8)["paths"][0]
    truth, found = np.array(wide)[:, 1], np.array(bold)[:, 1]
    assert truth == pytest.approx(astray.push(np.linspace(0, 6, 201), 6), abs=1e-4)
    error = np.linalg.norm(found - truth) / np.linalg.norm(truth)
    shown = frames[-1].marks["off the solution, in %"]["in bold"]
    assert 100 * error == pytest.approx(shown, abs=0.02)

    # The law with differences instead of the slopes of the network.
    task = astray.Task(s)
    theta = task.loss(task.fine).start(range(astray.STARTS))
    t, h = task.fine[0], 1e-5
    u, before, after = (task.says(theta, t + move) for move in (0, -h, h))
    off = (after - before) / (2 * h) + u - 6 * np.exp(-(((t - 3) / 0.1) ** 2))
    assert task.broken(theta) == pytest.approx(off, abs=1e-5)
    cost = (off**2).mean(axis=1) + 10 * (task.says(theta, np.zeros(1))[:, 0] - 1) ** 2
    assert task.loss(task.fine).value(theta) == pytest.approx(cost, rel=1e-5)


def success(method, **other):
    """How many of 30 networks find the solution, and the last frame of the first ten."""
    every = []
    for seed in range(3):
        s = settings("astray", method, seed=seed, **other)
        every.append(list(LABS["astray"].methods[method].run(s))[-1])
    return sum(int(one.scores[0][0].split()[0]) for one in every), every[0]


def test_growth_gets_stuck_at_zero_and_a_growing_range_helps():
    """Measured: 11, 29 and 13 of 30. Another processor may move a few of them."""
    stuck, last = success("at_once")
    assert stuck < 18
    costs = last.marks["cost, as a power of ten"]
    # The cost is low, and as low at places nobody has asked: it does not tell.
    assert max(costs.values()) < -2 and abs(costs["everywhere"] - costs["where it is asked"]) < 0.3
    assert last.marks["off the solution, in %"]["in bold"] > 90
    assert success("longer")[0] > 24
    assert success("moving")[0] < 20


def test_a_push_is_missed_and_moving_the_times_helps():
    """Measured: 2, 8 and 19 of 30."""
    missed, last = success("at_once", law="push", far=6, start=4)
    costs = last.marks["cost, as a power of ten"]
    assert missed < 8 and costs["everywhere"] > costs["where it is asked"] + 2
    assert success("moving", law="push", far=6)[0] > missed + 6


def test_piece_by_piece_does_harm_to_a_spring():
    """Measured: 23 and 6 of 30."""
    long = {"law": "spring", "far": 20, "points": 60}
    assert success("at_once", **long)[0] > success("longer", **long)[0] + 6


def test_the_times_stay_inside_and_only_a_part_of_them_moves():
    s, frames = example("astray", "Ask where it is broken")
    asked = np.array([one for one in frames[-1].layers if one["kind"] == "dots"][0]["at"])[:, 0]
    assert len(asked) == s.points and 0 < asked.min() and asked.max() < s.far
    assert (np.abs(asked - s.far / 2) < 0.3).sum() > 10
    assert set(astray.evenly(s.points // 2, s.far).round(4)) <= set(asked)


# ---- One network for every setting


@pytest.mark.parametrize("law", family.LAWS)
@pytest.mark.parametrize("k", [0, 0.6, 3])
def test_the_solutions_for_every_k_are_those_of_runge_kutta(law, k):
    slope, begin = {
        "spring": (lambda _t, u: np.array([u[1], -k * u[1] - 4 * u[0]]), [1, 0]),
        "growth": (lambda _t, u: k * u * (1 - u), [0.1]),
        "swing": (lambda t, u: np.sin(2 * t) - k * u, [1]),
    }[law]
    theirs = runge_kutta(slope, begin, family.FAR, 6000)[:, 0]
    ours = family.LAWS[law][2](np.linspace(0, family.FAR, 6001), k)
    assert np.abs(ours - theirs).max() < 1e-9


def average(method, **other):
    s = settings("family", method, **other)
    last = list(LABS["family"].methods[method].run(s))[-1]
    return last.marks["off the solution, in %"]["for all k from 0 to 2"]


@pytest.mark.parametrize("law", family.LAWS)
def test_one_training_is_enough_for_every_k(law):
    """Measured: 0.2 to 3.6 % at worst in ten seeds, and 7 to 71 % for copies of four solutions."""
    errors = [average("together", law=law, seed=seed) for seed in range(3)]
    assert max(errors) < 5
    assert np.median([average("copied", law=law, seed=seed) for seed in range(3)]) > 3
    assert average("alone", law=law) > 30


def test_the_slider_trains_nothing_again(monkeypatch):
    s = settings("family", "together", steps=60)
    before = list(LABS["family"].methods["together"].run(s))
    monkeypatch.setattr(family, "train", None)
    for s.k in (0.0, 1.3, 3.0):
        after = list(LABS["family"].methods["together"].run(s))
        assert after[-1].facts["Steps for this k alone"] == "0"
        assert after[-1].scores[0] != before[-1].scores[0]
        assert after[-1].scores[1] == before[-1].scores[1]


def test_beyond_its_training_the_law_breaks():
    _, inside = example("family", "Move the friction")
    _, outside = example("family", "Beyond what it knows")
    name = "law broken for this k, as a power of ten"
    assert outside[-1].marks[name] > inside[-1].marks[name] + 1.5
    assert outside[-1].marks["off the solution, in %"]["for this k"] > 10


def test_the_broken_law_is_that_of_differences():
    task = family.Task("spring", "all", 2.0, 12, 50, 3)
    k, h = 1.3, 1e-3
    x = [np.column_stack([family.T + move, np.full(len(family.T), k)]) for move in (-h, 0, h)]
    before, u, after = (
        task.network.forward(task.theta, one[None], frozenset({(0, 0)}), task.scales)[0][(0, 0)]
        for one in x
    )
    off = (after - 2 * u + before) / h**2 + k * (after - before) / (2 * h) + 4 * u
    assert task.broken(task.theta, k) == pytest.approx(off.ravel(), abs=1e-4)


# ---- Finding the law


def found(method, **other):
    """The numbers of the last step by the names of their terms, for every variable."""
    s = settings("law", method, **other)
    data = law.Data(s)
    terms = [name for name, _term in law.candidates(data.names, s.power, s.waves == "waves")]
    rows = {"slopes": law.from_slopes, "weak": law.from_sums}[method]
    left, right = rows(data, law.candidates(data.names, s.power, s.waves == "waves"), s.window)
    laws = []
    for one in right.T:
        some = law.Sum(left, one)
        while some.on and some.rise.min() < s.keep:
            some.drop(int(some.rise.argmin()))
        laws.append({name: v for name, v in zip(terms, some.numbers(), strict=True) if v})
    return laws


FITTING = {"butterfly": {"power": 2, "moments": 250}, "pendulum": {"waves": "waves"}}


@pytest.mark.parametrize("method", ["slopes", "weak"])
@pytest.mark.parametrize("name", law.LAWS)
def test_the_law_behind_the_measurements_is_found(name, method):
    truth = law.LAWS[name][3]
    for noise, close in ((0, 0.02), (0.01, 0.08)):
        ours = found(method, law=name, noise=noise, **FITTING.get(name, {}))
        assert [set(one) for one in ours] == [set(one) for one in truth]
        for one, right in zip(ours, truth, strict=True):
            assert one == pytest.approx(right, rel=close if name != "butterfly" else 0.15)


@pytest.mark.parametrize("name", law.LAWS)
def test_the_terms_are_those_of_the_slopes(name):
    """What a law is said to be is what the measurements are made with."""
    slope, starts, _far, truth = law.LAWS[name]
    u = np.random.default_rng(0).uniform(*np.array(starts, float).T[:, :, None], (len(starts), 9))
    terms = dict(law.candidates("xyz"[: len(starts)], 3, True))
    for ours, theirs in zip(slope(u), truth, strict=True):
        assert ours == pytest.approx(sum(v * terms[n](u) for n, v in theirs.items()))


def test_sums_find_the_law_where_slopes_fail():
    """Measured: 18 of 20 and 9 of 20."""
    right = [{"x", "x y"}, {"x y", "y"}]
    many = {
        method: sum(
            [set(one) for one in found(method, law="hunters", noise=0.1, data_seed=k)] == right
            for k in range(10)
        )
        for method in ("slopes", "weak")
    }
    assert many["weak"] >= 7 > many["slopes"]


def test_what_a_term_is_worth_is_what_is_lost_without_it():
    rng = np.random.default_rng(0)
    left, right = rng.normal(size=(40, 6)), rng.normal(size=40)
    one = law.Sum(left, right)
    whole = np.linalg.lstsq(left, right, rcond=None)[1][0]
    for k in range(6):
        less = np.linalg.lstsq(np.delete(left, k, axis=1), right, rcond=None)[1][0]
        assert one.rise[k] == pytest.approx(np.sqrt((less - whole) / (right @ right)))


def test_hares_and_lynx_agree_with_a_published_fit():
    """B. Carpenter, Predator-Prey Population Dynamics (Stan, 2018): means and their spreads."""
    s, frames = example("law", "Hares and lynx, really counted")
    hare, lynx = found("weak", law="furs", power=s.power, window=s.window, keep=s.keep)
    assert set(hare) == {"Hare", "Hare Lynx"} and set(lynx) == {"Lynx", "Hare Lynx"}
    ours = hare["Hare"], -hare["Hare Lynx"], -lynx["Lynx"], lynx["Hare Lynx"]
    theirs = (0.55, 0.06), (0.028, 0.004), (0.80, 0.09), (0.024, 0.004)
    for value, (mean, spread) in zip(ours, theirs, strict=True):
        assert abs(value - mean) < 2 * spread
    assert frames[-1].facts["Hare′"] == "0.529 Hare − 0.0251 Hare Lynx"


def test_a_missing_word_is_replaced_by_the_beginning_of_its_series():
    turn = found("weak", law="pendulum")[1]
    assert set(turn) == {"x", "x³"}
    assert turn["x"] == pytest.approx(-4, abs=0.15) and 0.45 < turn["x³"] < 0.67


def test_a_table_of_ones_own(client):
    """Two runs in one table, with a column of words, a gap and a comma for the point."""
    t = np.arange(0, 6, 0.1)
    rows = [f"{a:.1f};{b * np.exp(-0.7 * a):.6f};x" for b in (3, 1) for a in t]
    rows[5] = "0.5;;x"
    content = "\n".join(["time;heat;note", *rows]).replace(".", ",")
    for method in ("slopes", "weak"):
        body = {"method": method, "table": content, "power": 2}
        answer = client.post("/run_lab/law", json=body).get_json()
        said = answer["frames"][-1]["say"]
        rate = re.fullmatch(r"No other term can go. The law is heat′ = −([\d.]+) heat\.", said)
        assert float(rate[1]) == pytest.approx(0.7, abs=0.01)
    for wrong in ("time;heat\n1;2", "a;b\n" + "\n".join(f"{k};1" for k in range(20))):
        answer = client.post("/run_lab/law", json={"table": wrong})
        assert answer.status_code == 400 and answer.get_json()["error"]


@pytest.mark.parametrize("times", [np.zeros(20), np.arange(8.0)])
def test_tables_that_say_too_little_are_refused(times):
    own = (("t", times), ("x", np.arange(len(times)) ** 2.0))
    with pytest.raises(InvalidInput):
        law.Data(settings("law", "weak", table=own))


# ---- Keeping the energy


def test_the_right_pendulum_has_the_right_period():
    """A swing from q takes 4 K(sin²(q/2)) / 2, with K from the mean of Gauss."""
    land = energy.Land("pendulum", 0)
    start = 0.7 * land.far
    path = energy.walk(land.moves, [start, 0], 1200)
    levels = land.energy(*path.T)
    assert np.abs(levels / levels[0] - 1).max() < 1e-5
    a, b = 1.0, np.cos(start / 2)
    for _ in range(8):
        a, b = (a + b) / 2, np.sqrt(a * b)
    period = 4 * (np.pi / (2 * a)) / 2
    # Where the speed goes from minus to plus the ball is at its outermost place again.
    p = path[:, 1]
    turns = np.flatnonzero((p[:-1] < 0) & (p[1:] >= 0))
    turns = [(k + p[k] / (p[k] - p[k + 1])) * energy.STRIDE for k in turns if path[k, 0] < 0]
    assert np.diff(turns) == pytest.approx(period, abs=2e-3)


@pytest.mark.parametrize("name", energy.LANDS)
def test_the_ground_and_its_slope_belong_together(name):
    height, slope, far, _fast = energy.LANDS[name]
    q, h = np.linspace(-far, far, 21), 1e-5
    assert slope(q) == pytest.approx((height(q + h) - height(q - h)) / (2 * h), abs=1e-8)


def drift(keeps, **other):
    """How far the energy is off at the most, as a part of the first one."""
    s = settings("energy", "keeper" if keeps else "ordinary", **other)
    one = energy.Learned(
        keeps, energy.Land(s.land, s.friction), s.noise, s.rows, s.neurons, s.steps, s.seed
    )
    begin = [s.start * one.land.far, 0]
    path = energy.walk(one.moves, begin, round(s.long / energy.STRIDE))
    levels = one.land.energy(*path.T)
    return float(np.abs(np.nan_to_num(levels, nan=np.inf) / levels[0] - 1).max()), one, path


def test_only_one_of_the_two_keeps_its_energy():
    """Measured with 20 seeds: 34 % in the middle, and 3 % at worst."""
    assert max(drift(True, seed=seed)[0] for seed in range(5)) < 0.08
    ordinary = [drift(False, seed=seed) for seed in range(5)]
    assert np.median([off for off, _one, _path in ordinary]) > 0.12
    # And yet the ordinary network knows the slopes nearly as well.
    assert max(one.off for _off, one, _path in ordinary) < 0.08


def test_the_own_energy_of_the_network_stays_the_same():
    """Also where it is wrong: that is what is built in."""
    for other in ({}, {"friction": 0.1}, {"land": "wells"}):
        _off, one, path = drift(True, **other)
        own = one.own_energy(path.T)
        assert np.ptp(own) < 1e-4 * one.land.most
        # Its movement follows from the slopes of that number.
        state, h = path[::100].T, 1e-5
        across, along = np.array([[h], [0]]), np.array([[0], [h]])
        slope = [
            (one.own_energy(state + move) - one.own_energy(state - move)) / (2 * h)
            for move in (across, along)
        ]
        assert one.moves(state) == pytest.approx(np.array([slope[1], -slope[0]]), abs=1e-5)


def test_with_friction_it_is_the_other_way_round():
    def ends(method):
        s = settings("energy", method, friction=0.05)
        last = list(LABS["energy"].methods[method].run(s))[-1]
        return last.marks["energy"]["the network"] - last.marks["energy"]["in truth"]

    assert ends("keeper") > 2 and abs(ends("ordinary")) < ends("keeper")
