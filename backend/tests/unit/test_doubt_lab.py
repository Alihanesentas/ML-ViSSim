"""The lab "Where to measure next": what really happens, and how unsure one should be."""

import numpy as np
import pytest

from labs import doubt


def test_the_swing_is_the_one_of_the_formula():
    world = doubt.World("swing", 0, 3)
    turn = np.sqrt(16 - 0.15**2)
    fades = np.exp(-0.15 * doubt.X)
    waves = np.column_stack([fades * np.cos(turn * doubt.X), fades * np.sin(turn * doubt.X)])
    parts, *_ = np.linalg.lstsq(waves, world.truth, rcond=None)
    assert np.abs(waves @ parts - world.truth).max() < 1e-5


@pytest.mark.parametrize("name", ["swing", "row"])
def test_the_doubt_is_that_of_the_two_unknown_numbers(name):
    """If the law holds, only two numbers are open. Their doubt can be found without a network."""
    world, noise = doubt.World(name, 0, 0), 0.05
    one = doubt.Bayes(world, 0.0005, noise, 0)
    if name == "swing":
        turn, fades = np.sqrt(16 - 0.15**2), np.exp(-0.15 * doubt.X)
        ways = np.column_stack([fades * np.cos(turn * doubt.X), fades * np.sin(turn * doubt.X)])
        pushed = np.zeros(doubt.PLACES)
    else:
        rise = np.sqrt(2) * doubt.X
        ways = np.column_stack([np.exp(-rise), np.exp(rise - rise[-1])])
        parts, *_ = np.linalg.lstsq(ways, world.truth, rcond=None)
        # One solution with the heating, from which all others differ by the two ways.
        pushed = world.truth - ways @ np.array([0.4, -0.2])
    seen, values = [0, 40, 75, 200], []
    for k, at in enumerate(seen):
        values.append(world.truth[at] + noise * (-1) ** k)
        for _ in one.learn(at, values[-1]):
            pass
    spread = np.linalg.inv(ways[seen].T @ ways[seen]) * noise**2
    parts = spread @ ways[seen].T @ (np.array(values) - pushed[seen]) / noise**2
    right = np.sqrt(np.einsum("ij,jk,ik->i", ways, spread, ways))
    assert np.abs(one.middle - pushed - ways @ parts).max() < 0.3 * noise
    assert one.unsure == pytest.approx(right, rel=0.12)


def test_one_measurement_after_the_other_is_the_same_as_all_at_once():
    world, noise = doubt.World("swing", 0, 1), 0.1
    one, whole = (doubt.Bayes(world, 0.05, noise, 1) for _ in range(2))
    seen = [20, 90, 150]
    lines, values = whole.shared[seen], world.truth[seen]
    inner = np.linalg.inv(whole.shared[np.ix_(seen, seen)] + noise**2 * np.eye(3))
    middle = whole.middle + lines.T @ inner @ (values - whole.middle[seen])
    shared = whole.shared - lines.T @ inner @ lines
    for at, value in zip(seen, values, strict=True):
        for _ in one.learn(at, value):
            pass
    assert one.middle == pytest.approx(middle, abs=1e-8)
    assert one.shared == pytest.approx(shared, abs=1e-8)


def off(kind, name="swing", hidden=0, trust=0.02, how="whole", count=2, seeds=8):
    found = []
    for seed in range(seeds):
        world, steps = doubt._asked(kind, name, hidden, trust, how, count, 0.05, seed)
        _seen, middle, unsure, *_ = steps[-1]
        inside = (np.abs(middle - world.truth) <= 2 * unsure).mean()
        found.append([doubt._off(world, middle), inside])
    return np.median(found, axis=0)


def test_with_the_law_two_measurements_are_enough():
    assert off("bayes")[0] < 0.1
    assert off("free", count=6)[0] > 0.5


def test_a_sensor_belongs_to_both_ends_of_the_greenhouse():
    world, steps = doubt._asked("bayes", "row", 0, 0.02, "whole", 2, 0.05, 0)
    assert sorted(at for at, _ in steps[-1][0]) == [0, doubt.PLACES - 1]
    assert off("bayes", "row")[0] < 0.15 < off("bayes", "row", how="even")[0]


def test_a_law_that_does_not_know_everything_makes_it_sure_and_wrong():
    wrong, inside = off("bayes", hidden=1, count=10)
    assert wrong > 0.3 and inside < 0.6
    less, wider = off("bayes", hidden=1, trust=0.2, count=10)
    assert less < 0.5 * wrong and wider > 0.8


def test_networks_that_agree_can_all_be_wrong():
    """Doing nothing at all also obeys the law of the swing, and all of them find that first."""
    _world, steps = doubt._asked("many", "swing", 0, 0.02, "whole", 1, 0.05, 0)
    assert steps[0][2].max() < 0.1 and doubt._off(_world, steps[0][1]) > 0.9
