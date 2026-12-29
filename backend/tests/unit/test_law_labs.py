"""The labs that learn a law of nature, against solutions that are known without them."""

from types import SimpleNamespace

import numpy as np
import pytest

from labs import LABS, astray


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
