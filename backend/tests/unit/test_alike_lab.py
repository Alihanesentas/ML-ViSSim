"""The lab "Learning without names": the slopes of its rules, the best places on a circle, and what
the examples say."""

import numpy as np
import pytest

from labs import alike

LAB = alike.ALIKE


@pytest.mark.parametrize("rule", alike.RULES)
def test_the_slope_is_that_of_the_cost(rule):
    z, h = np.random.default_rng(0).normal(size=(12, 2)), 1e-6
    if rule == "spread":
        z = z * 0.4  # so that its spread is too small and this part has something to say
    cost, slope = alike.RULES[rule](z)
    assert np.isfinite(cost)
    for place in np.ndindex(z.shape):
        step = np.zeros_like(z)
        step[place] = h
        real = (alike.RULES[rule](z + step)[0] - alike.RULES[rule](z - step)[0]) / (2 * h)
        assert slope[place] == pytest.approx(real, abs=1e-7)


def test_on_a_circle_the_best_is_known():
    """Partners on one place, and all pairs evenly around the circle (Wang and Isola)."""
    rng = np.random.default_rng(1)
    z = rng.normal(size=(10, 2))
    for _ in range(6000):
        z = z - 1.0 * alike.on_the_circle(z)[1]
        z = z / np.linalg.norm(z, axis=1, keepdims=True)
    assert z[:5] == pytest.approx(z[5:], abs=1e-3)
    turn = np.sort(np.arctan2(z[:5, 1], z[:5, 0]))
    assert np.diff(turn) == pytest.approx([2 * np.pi / 5] * 4, abs=1e-3)


def test_the_views_are_the_digit_moved_by_whole_dots():
    x = alike.digits("five")[0][:40]
    seen = alike.view(x, np.random.default_rng(2), 1, 0.0).reshape(-1, 8, 8)
    for one, two in zip(x.reshape(-1, 8, 8), seen, strict=True):
        wide = np.pad(one, 2)
        moved = [wide[2 + a : 10 + a, 2 + b : 10 + b] for a in (-1, 0, 1) for b in (-1, 0, 1)]
        # Only as light as one factor for all dots makes it.
        fits = [
            np.abs(two - two.sum() / max(m.sum(), 1e-9) * m).max() < 1e-9
            for m in moved
            if two.max() < 1.2
        ]
        assert any(fits) or two.max() >= 1.2


def ends(way, some="five", push=1, seeds=3):
    found = []
    for seed in range(seeds):
        _, y, _, new_y = alike.digits(some)
        _, at, new, moved, _ = alike.learned(way, some, 500, push, 0.1, seed)[-1]
        at, y = at[: alike.BANK], y[: alike.BANK]
        found.append(
            [
                alike.neighbours(at[: alike.BANK], y[: alike.BANK], one, new_y)
                for one in (new, moved)
            ]
            + [float(new.std(axis=0).mean())]
        )
    return np.median(found, axis=0)


def test_the_examples_say_how_many_stand_among_their_own_kind():
    assert ends("plane")[:2] == pytest.approx([0.90, 0.88], abs=0.05)
    good, still, _ = ends("plane", push=0)
    assert good == pytest.approx(0.91, abs=0.05) and still == pytest.approx(0.48, abs=0.08)
    assert ends("straight", seeds=1)[:2] == pytest.approx([0.72, 0.35], abs=0.01)


def test_the_examples_say_what_does_not_work():
    good, _, spread = ends("together")
    assert spread < 0.05 and good < 0.55
    assert ends("plane", "all", seeds=2)[:2] == pytest.approx([0.60, 0.56], abs=0.05)
    assert ends("straight", "all", seeds=1)[:2] == pytest.approx([0.64, 0.26], abs=0.01)
