"""The lab "Keeping it upright": its physics, its slopes, its formula, and what is learned."""

from types import SimpleNamespace

import numpy as np
import pytest

from labs import balance
from labs.slopes import Layers, Value, joined


def test_a_hanging_pole_swings_as_fast_as_the_formula_says():
    """On a cart that rolls freely it is faster than on a wall: g (M + m) / (M l), not g / l."""
    state, tip = np.array([0.0, 0.0, np.pi + 0.01, 0.0]), 0.8
    tilts = []
    for _ in range(1000):
        state = np.array(balance.moved(state, 0.0, tip))
        tilts.append(state[2] - np.pi)
    turns = np.flatnonzero(np.diff(np.sign(tilts)))
    swing = 2 * np.diff(turns).mean() * balance.STEP
    right = 2 * np.pi / np.sqrt(balance.GRAVITY * (balance.CART + tip) / balance.CART)
    assert swing == pytest.approx(right, rel=0.005)


def test_without_a_force_nothing_is_won_or_lost():
    state, tip = np.array([0.0, 0.3, 2.0, 0.0]), 0.5

    def kept(state):
        x, v, tilt, turn = state
        across, down = v + turn * np.cos(tilt), -turn * np.sin(tilt)
        moving = balance.CART * v**2 / 2 + tip * (across**2 + down**2) / 2
        return moving + tip * balance.GRAVITY * np.cos(tilt), balance.CART * v + tip * across

    first = kept(state)
    for _ in range(250):
        state = np.array(balance.moved(state, 0.0, tip))
        energy, push = kept(state)
        assert energy == pytest.approx(first[0], abs=0.07)  # of 10 between the top and below
        assert push == pytest.approx(first[1], abs=0.005)


def test_the_formula_costs_what_the_riccati_equation_says():
    """The cost of all the steps to come, added up one by one, is x' P x."""
    gain, value, (a, b, cost, dear) = balance.formula()
    assert np.abs(np.linalg.eigvals(a - b @ gain[None])).max() < 1
    state = first = np.array([0.3, -0.1, 0.1, 0.2])
    whole = 0.0
    for _ in range(3000):
        push = -gain @ state
        whole += state @ cost @ state + dear * push**2
        state = a @ state + b[:, 0] * push
    assert whole == pytest.approx(first @ value @ first, rel=1e-9)


def test_the_slopes_agree_with_small_differences():
    rng = np.random.default_rng(1)
    network, starts = Layers(balance.SIZES, rng), balance._starts(rng, 4, 0.3)

    def lost():
        state = [Value(row[:, None]) for row in starts]
        for _ in range(5):
            x, v, tilt, turn = state
            sees = joined([x * 0.5, v * (1 / 3), tilt.sin(), tilt.cos(), turn * 0.25])
            state = balance.moved(state, network(sees).tanh() * balance.STRONG)
        return (state[2] * state[2] + state[0] * state[1]).sum()

    lost().back()
    for w in network.weights:
        slope, at = w.slope.copy(), tuple(rng.integers(size) for size in w.data.shape)
        w.data[at] += 1e-6
        up = lost().data
        w.data[at] -= 2e-6
        down = lost().data
        w.data[at] += 1e-6
        assert slope[at] == pytest.approx((up - down) / 2e-6, rel=1e-4, abs=1e-7)


def stands(driver, tilt, late=0, push=1.0):
    path, _ = balance.ride(driver, [[0.0], [0.0], [tilt], [0.0]], balance.LONG, late, push=push)
    end = path[-25:, :, 0]
    return bool((np.cos(end[:, 2]) > 0.9).all() and abs(end[-1, 0]) < balance.RAIL)


def test_the_formula_holds_only_small_tilts():
    driver = balance.Driver()
    assert [stands(driver, np.radians(tilt)) for tilt in (20, 30, 40, 60)] == [1, 1, 0, 0]
    assert not stands(driver, 3.1)


def test_following_the_slope_learns_to_hold_the_pole_but_not_to_swing_it_up():
    near = np.radians(20)
    good = [balance.Driver(balance.by_slopes(60, near, seed)[0][-1]) for seed in range(4)]
    assert sum(stands(one, 0.3) for one in good) >= 3
    assert not any(stands(one, np.pi - 0.05) for one in good)
    # One step of delay is no trouble, two are too many.
    assert stands(good[0], 0.3, late=1) and not stands(good[0], 0.3, late=2)
    # From everywhere at once it learns nothing.
    assert not stands(balance.Driver(balance.by_slopes(60, np.pi, 0)[0][-1]), 0.1)


def test_trying_learns_to_swing_the_pole_up():
    """With 12 of 20 seeds it does so from nearly every start. These are three of them."""
    settings = {"begin": "down", "push": 1.0, "tip": 0.1, "late": 0, "rounds": 200, "far": 180}
    good = 0
    for seed in (0, 7, 9):
        *_, end = balance.trying(SimpleNamespace(**settings, seed=seed))
        good += float(end.scores[0][0].split()[0]) > 5 and float(end.scores[1][0].split()[0]) > 70
    assert good >= 2
