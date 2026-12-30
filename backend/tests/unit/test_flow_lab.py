"""The lab "Layers that flow": its steps, its slopes, and what it says about flows and jumps."""

from functools import lru_cache

import numpy as np
import pytest

from labs import flow


def test_the_steps_agree_with_a_flow_that_is_known():
    """x' = A x with a turn and a pull: the answer is a turned and smaller place."""
    turn, pull = 2.0, -0.5
    field = np.array([[pull, turn], [-turn, pull]])
    x = np.random.default_rng(0).normal(size=(20, 2))
    c, s = np.cos(turn), np.sin(turn)
    right = np.exp(pull) * x @ np.array([[c, s], [-s, c]])

    def off(count):
        return np.abs(flow.carried(lambda at, _t: at @ field, x, count)[-1] - right).max()

    assert off(60) < 1e-6
    assert off(10) / off(20) == pytest.approx(
        16, rel=0.2
    )  # half the step, a sixteenth of the error


@pytest.mark.parametrize("flows", [True, False])
def test_the_slopes_agree_with_small_differences(flows):
    rng = np.random.default_rng(1)
    way = flow.Way(flows, 3, 6, 3, rng)
    x = way.lifted(rng.normal(size=(5, 2)))

    def lost():
        return ((way.through(x)[-1] @ way.line + way.shift) ** 2).sum()

    lost().back()
    slopes = [w.slope.copy() for w in way.weights]
    for w, slope in zip(way.weights, slopes, strict=True):
        at = tuple(rng.integers(size) for size in w.data.shape)
        w.data[at] += 1e-6
        up = lost().data
        w.data[at] -= 2e-6
        down = lost().data
        w.data[at] += 1e-6
        assert slope[at] == pytest.approx((up - down) / 2e-6, rel=1e-5, abs=1e-7)


def grown(way, x):
    """How much a small piece around every place has grown at the end."""
    ends = [way.run(x + m)[-1] - way.run(x - m)[-1] for m in flow.STEP * np.eye(way.size)]
    return np.linalg.det(np.stack(ends, axis=-1) / (2 * flow.STEP))


def test_a_small_piece_grows_as_liouville_says():
    """The logarithm of its growth is the divergence of the current, added up along the way."""
    way, x, _kind = flow.learned(True, "ring", 2, 200, 16, 8, 300, 0)
    path, times = way.run(x), np.linspace(0, 1, flow.FRAMES + 1)
    spread = np.zeros((len(times), len(x)))
    for k, (at, t) in enumerate(zip(path, times, strict=True)):
        for i, move in enumerate(flow.STEP * np.eye(2)):
            change = way.field(at + move, t).data - way.field(at - move, t).data
            spread[k] += change[:, i] / (2 * flow.STEP)
    # The rule of Simpson, as exact as the steps of Runge–Kutta.
    parts = np.ones(len(times))
    parts[1:-1:2], parts[2:-1:2] = 4, 2
    whole = parts @ spread / (3 * flow.FRAMES)
    assert np.log(grown(way, x)) == pytest.approx(whole, abs=0.01)


def test_the_flow_can_be_carried_back():
    way, x, _kind = flow.learned(True, "ring", 2, 200, 16, 8, 300, 0)
    end = way.run(x)[-1]
    back = flow.carried(lambda at, t: way.field(at, t).data, end, flow.FRAMES, 1.0, 0.0)[-1]
    assert np.abs(back - x).max() < 1e-4


@lru_cache
def ends(flows, size, count=8, seeds=4):
    """For every seed: wrong if carried finely, wrong at the steps of the training, turned over."""
    found = []
    for seed in range(seeds):
        way, _x, _kind = flow.learned(flows, "ring", size, 200, 16, count, 300, seed)
        fresh, right = flow.places("ring", 4000, np.random.default_rng(10**6 + seed))
        fresh = way.lifted(fresh)
        found.append(
            [way.wrong(fresh, right), way.wrong(fresh, right, count), way.turned(fresh[:200])]
        )
    return np.array(found)


def test_a_flow_in_the_plane_never_frees_the_disc():
    """Measured with 20 seeds: never none wrong. With one more direction, none with 18 of them."""
    plane, more = ends(True, 2), ends(True, 3)
    assert plane[:, 0].min() > 0 and np.median(plane[:, 0]) < 0.03
    assert np.median(more[:, 0]) < 0.001
    assert plane[:, 2].max() == 0 and more[:, 2].max() == 0


def test_only_jumps_turn_the_plane_over():
    assert ends(False, 2)[:, 2].min() > 0.05


def test_a_flow_that_was_trained_with_one_step_is_none():
    fine, coarse, _turned = ends(True, 2, count=1, seeds=4).T
    assert np.median(coarse) < 0.03 < np.median(fine)
    # With eight steps it makes no difference any more.
    fine, coarse, _turned = ends(True, 2).T
    assert np.abs(fine - coarse).max() < 0.005
