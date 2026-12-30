"""The labs that learn a law of nature, against solutions that are known without them."""

from types import SimpleNamespace

import numpy as np
import pytest

from labs import LABS, astray, family


def settings(lab, method, **other):
    one = LABS[lab]
    every = (*one.settings, *one.methods[method].settings)
    usual = {s.name: next(iter(s.options)) if hasattr(s, "options") else s.value for s in every}
    return SimpleNamespace(**{"added": [], **usual, **other})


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
