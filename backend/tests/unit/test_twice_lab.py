"""The lab "The error that falls twice": how the last weights are found, and where the peak is."""

import numpy as np
import pytest

from labs import twice


@pytest.mark.parametrize("width", [5, 12, 40])
def test_the_weights_agree_with_other_ways_to_them(width):
    draw = twice.Draw(15, 0.1, 3)
    table = draw.seen[:, :width]
    right, *_ = np.linalg.lstsq(table, draw.y, rcond=None)
    assert twice.fitted(table, draw.y)[0] == pytest.approx(right, rel=1e-5, abs=1e-6)
    ridge = np.linalg.solve(table.T @ table + 0.01 * np.eye(width), table.T @ draw.y)
    assert twice.fitted(table, draw.y, penalty=0.01)[0] == pytest.approx(ridge, abs=1e-8)
    weights, rate = np.zeros(width), 1 / np.linalg.norm(table, 2) ** 2
    for _ in range(500):
        weights = weights - rate * table.T @ (table @ weights - draw.y)
    assert twice.fitted(table, draw.y, steps=500, rate=rate)[0] == pytest.approx(weights, abs=1e-8)


def middle(way, much=0.0, noise=0.1):
    """At best with few neurons, with as many as points, and with a thousand."""
    wide, found = list(twice.widths(20)), []
    for seed in range(20):
        _draw, (_curves, errors, *_) = twice._straight(way, much, 20, noise, seed)
        found.append([min(errors[:15]), errors[wide.index(20)], errors[-1]])
    return np.median(found, axis=0)


def test_the_error_falls_twice():
    few, enough, many = middle("smallest")
    assert enough > 5 * few and enough > 5 * many


def test_without_noise_the_second_valley_is_the_deeper_one():
    few, enough, many = middle("smallest", noise=0.0)
    assert many < 0.5 * few < enough


def test_a_penalty_or_an_early_end_takes_the_peak_away():
    for way, much in (("penalty", 0.01), ("descent", 1000)):
        few, enough, many = middle(way, much)
        assert enough < 1.5 * max(few, many)


def test_from_as_many_neurons_as_points_on_every_point_is_hit():
    wide = twice.widths(20)
    _draw, (_curves, _errors, missed, *_) = twice._straight("smallest", 0.0, 20, 0.1, 17)
    missed = np.array(missed)
    assert missed[wide >= 24].max() < 1e-4 and missed[wide < 15].min() > 0.02


def test_the_slopes_of_the_whole_training_are_right():
    """The first step of Adam only tells their signs."""
    draw = twice.Draw(10, 0.1, 1)
    _draw, (before, *_) = twice._whole(1, 10, 0.1, 1)
    # From weights of zero, only the last ones move at first, each by the rate, against its slope.
    width = 5
    table = draw.seen[:, :width]
    way = np.sign(table.T @ draw.y)
    moved = draw.whole[:, :width] @ (way * 0.2 * twice.RATE)
    assert before[list(twice.TRAINED).index(width)] == pytest.approx(moved, abs=1e-6)


def test_an_ordinary_training_learns_the_curve():
    errors = [twice._whole(1500, 20, 0.1, seed)[1][1] for seed in range(3)]
    ends = np.median(errors, axis=0)
    assert ends[0] > 0.4 and ends[-1] < 0.15
