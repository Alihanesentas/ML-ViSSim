"""The lab "How far ahead": the chaos of Lorenz, and how long the forecasts stay right."""

import numpy as np
import pytest

from labs import chaos


def test_a_tiny_distance_grows_as_fast_as_published():
    """0.9056 for the usual numbers (D. Viswanath, 1998). Without chaos it shrinks instead."""
    assert chaos.growth(28) == pytest.approx(0.9056, rel=0.03)
    assert chaos.growth(20) < 0


def test_at_rest_it_shrinks_as_the_slopes_there_say():
    """Near a resting place the largest real part of the eigenvalues tells how fast."""
    heat = 15.0
    x, z = np.sqrt(8 / 3 * (heat - 1)), heat - 1
    slopes = np.array([[-10, 10, 0], [heat - z, -1, -x], [x, x, -8 / 3]])
    assert chaos.growth(heat) == pytest.approx(np.linalg.eigvals(slopes).real.max(), rel=0.01)


def test_smaller_steps_change_little():
    begin = np.array([1.0, 2.0, 20.0])
    fine = begin
    for _ in range(400):
        fine = chaos.step(fine, 28, chaos.STEP / 4)
    assert chaos.path(begin, 100, 28)[-1] == pytest.approx(fine, abs=1e-3)


def ahead(way, digits=0, learn=80, neurons=300, seeds=6, long=30.0):
    ends = []
    for seed in range(seeds):
        world = chaos._world(28, seed, long)
        found, _cloud = chaos._foretold(way, 28, digits, long, learn, neurons, seed)
        ends.append(chaos.right_until(found, world.truth, world.size))
    return np.median(ends)


def test_a_thousand_times_more_exact_buys_a_little_time():
    """ln(1000) / 0.9 is 7.6."""
    ends = [ahead("law", digits) for digits in (3, 6, 9)]
    assert np.diff(ends) == pytest.approx([7.6, 7.6], abs=2.5)


def test_a_network_foretells_what_nobody_told_it():
    assert ahead("echo") > 6 and ahead("powers") > 4
    assert ahead("echo", neurons=50) < 5


def test_the_climate_stays_right_when_the_weather_is_lost():
    world = chaos._world(28, 0, 30.0)
    found, _cloud = chaos._foretold("echo", 28, 0, 30.0, 80, 300, 0)
    # The highest places and the average height of the last half.
    late, true = found[-750:, 2], world.past[:, 2]
    assert late.max() == pytest.approx(true.max(), abs=4)
    assert late.mean() == pytest.approx(true.mean(), abs=2)
