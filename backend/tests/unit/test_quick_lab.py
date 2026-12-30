"""The lab "Learning to learn": the slopes, the slope through a step, and what the examples say."""

from types import SimpleNamespace

import numpy as np
import pytest

from labs import quick
from labs.flat import Flat
from labs.lab import Choice
from labs.quick import FAR, Many

LAB = quick.QUICK


def settings(method, **other):
    dials = (*LAB.settings, *LAB.methods[method].settings)
    usual = {
        one.name: next(iter(one.options)) if isinstance(one, Choice) else one.value for one in dials
    }
    return SimpleNamespace(**({"added": []} | usual | other))


def test_many_networks_at_once_are_each_one_of_its_own():
    rng = np.random.default_rng(0)
    w = np.stack([Many.begin(rng) for _ in range(3)])
    x, y = rng.uniform(-FAR, FAR, (3, 7)), rng.normal(size=(3, 7))
    slopes = Many.slopes(w, x, y)
    for k in range(3):
        one = Flat((1, quick.WIDTH, quick.WIDTH, 1), rng)
        one.w = w[k]
        seen = one.through(x[k][:, None] / (FAR / 2))
        assert Many.says(w, x)[k] == pytest.approx(seen[-1][:, 0], abs=1e-12)
        pull = 2 * (seen[-1] - y[k][:, None]) / 7
        assert slopes[k] == pytest.approx(one.slopes(seen, pull), abs=1e-12)


def test_the_slope_through_a_step():
    """MAML: how the cost after a step changes with the weights before it."""
    rng = np.random.default_rng(1)
    w = Many.begin(rng)[None]
    first = rng.uniform(-FAR, FAR, (1, 5)), rng.normal(size=(1, 5))
    other = rng.uniform(-FAR, FAR, (1, 5)), rng.normal(size=(1, 5))

    def after(w):
        there = w - quick.STEP * Many.slopes(w, *first)
        return ((Many.says(there, other[0]) - other[1]) ** 2).mean()

    slope = Many.slopes(w - quick.STEP * Many.slopes(w, *first), *other)
    through = quick.through_the_step(w, slope, *first)[0]
    h, wrong = 1e-5, 0.0
    for k in rng.choice(w.shape[1], 25, replace=False):
        step = h * np.eye(w.shape[1])[k]
        real = (after(w + step) - after(w - step)) / (2 * h)
        assert through[k] == pytest.approx(real, abs=1e-7)
        wrong = max(wrong, abs(slope[0, k] - real))
    # Without the bend it is another number.
    assert wrong > 1e-3


def after(method, steps, **other):
    s = settings(method, **other)
    found = [quick.usually(method, s.points, s.rounds, k, 10, s.pitch)[steps] for k in range(2)]
    return float(np.mean(found))


@pytest.mark.parametrize(
    ("method", "other", "off", "about"),
    [
        ("maml", {}, 0.18, 0.04),
        ("reptile", {}, 0.20, 0.05),
        ("average", {}, 0.71, 0.13),
        ("none", {}, 1.07, 0.12),
        ("maml", {"points": 1}, 0.52, 0.07),
        ("maml", {"pitch": 1.6}, 1.27, 0.15),
    ],
)
def test_the_examples_say_how_far_it_is_off(method, other, off, about):
    assert after(method, 10, **other) == pytest.approx(off, abs=about)


def test_practice_does_not_help_before_the_first_step():
    before = [after(method, 0) for method in ("maml", "reptile", "average")]
    assert before == pytest.approx([0.8] * 3, abs=0.05)
    assert after("maml", 1) < 0.4 < after("average", 1)


def test_a_click_chooses_where_the_wave_is_measured():
    *_, last = LAB.methods["none"].run(settings("none", added=[(1.0, 2.0), (-2.0, 0.0)]))
    points = last.layers[-1]
    assert points["at"] == [
        [-2.0, round(1.5 * np.sin(-3.0), 4)],
        [1.0, 0.0],
    ]
