"""How a run has ended is told from its own numbers, and the limits of the theory hold."""

from types import SimpleNamespace

import numpy as np
import pytest

from core import outcome
from core.outcome import Diverged, Watched, collapsed, judged, radius, stable_leapfrog, stable_rate
from labs import LABS
from labs.endings import LIMITS, WATCHED, closed_loop, ending, moments, until
from labs.lab import Choice, Dial, Frame, dots

COST = Watched("cost", None, "the cost")


def settings_of(lab, method, **more):
    known = (*LABS[lab].settings, *LABS[lab].methods[method].settings)
    usual = {
        one.name: next(iter(one.options)) if isinstance(one, Choice) else one.value for one in known
    }
    return SimpleNamespace(added=[], table=None, given=None, **(usual | more))


def run_of(lab, method, **more):
    settings = settings_of(lab, method, **more)
    frames, broke = until(LABS[lab].methods[method].run(settings))
    return frames, ending(lab, method, settings, frames, broke)


def descent(rate, hessian, steps=200):
    """The cost of gradient descent on w·H·w/2."""
    w, costs = np.ones(len(hessian)), []
    for _ in range(steps + 1):
        costs.append(w @ hessian @ w / 2)
        w = w - rate * hessian @ w
    return costs


@pytest.mark.parametrize("seed", range(4))
def test_gradient_descent_turns_at_two_over_the_largest_eigenvalue(seed):
    root = np.random.default_rng(seed).normal(size=(3, 3))
    hessian = root @ root.T + 0.1 * np.eye(3)
    most = stable_rate(hessian)
    assert most == pytest.approx(2 / np.linalg.eigvalsh(hessian).max())
    steps = range(201)
    below, above = (descent(part * most, hessian) for part in (0.98, 1.05))
    assert below[-1] < below[0]
    assert judged(steps, above, COST)["kind"] == outcome.DIVERGED
    assert judged(steps, below, COST)["kind"] in (outcome.CONVERGED, outcome.MOVING)


def test_every_kind_of_end_is_told_with_its_number():
    steps = np.arange(101)
    fall = np.exp(-steps / 5)
    assert judged(steps, fall, COST)["kind"] == outcome.CONVERGED
    slow = judged(steps, 1 - steps / 200, COST)
    assert slow["kind"] == outcome.MOVING and slow["value"] == pytest.approx(0.2)
    swings = judged(steps, fall + 0.1 * (-1.0) ** steps, COST)
    assert swings["kind"] == outcome.OSCILLATING and swings["value"] == pytest.approx(0.2, rel=0.01)
    flat = judged(steps, 1 - 0.01 * (1 - fall), COST)
    assert flat["kind"] == outcome.PLATEAU and flat["value"] == pytest.approx(0.01, rel=0.01)
    worse = judged(steps, 3 - 2 * fall, COST)
    assert (
        worse["kind"] == outcome.PLATEAU and "worse than at the start: 3, before 1" in worse["says"]
    )


def test_a_cost_that_grows_has_diverged_at_the_first_step_above_a_hundred_times():
    values = 2.0 ** np.arange(30)
    told = judged(range(30), values, COST)
    assert told["kind"] == outcome.DIVERGED and told["step"] == 7  # 2^7 is the first one above 100
    values[20] = np.inf
    assert judged(range(30), values, COST)["step"] == 20
    # One that has come back down has not.
    assert judged(range(32), [*2.0 ** np.arange(30), 0.5, 0.5], COST)["kind"] != outcome.DIVERGED
    # A reward may grow as much as it likes.
    high = Watched("return", None, "the return", low=False)
    assert judged(range(30), 2.0 ** np.arange(30), high)["kind"] != outcome.DIVERGED


def test_a_search_that_stands_still_away_from_the_best_value_is_stuck():
    best = Watched("best", None, "the best cost", goal=0, near=0.01)
    values = [9, 5, 2, 1, 1, 1, 1, 1, 1, 1, 1]
    told = judged(range(11), values, best)
    assert told["kind"] == outcome.PLATEAU and "since step 3" in told["says"]
    assert judged(range(11), [9, 5, 2, 0, 0, 0, 0, 0, 0, 0, 0], best)["kind"] == outcome.CONVERGED


def test_points_that_have_become_one_have_collapsed():
    rng = np.random.default_rng(0)
    start = rng.normal(size=(40, 2))
    assert collapsed(start, 1 + 1e-5 * start, "samples")["kind"] == outcome.COLLAPSED
    assert collapsed(start, 0.5 * start, "samples") is None


def test_nothing_is_said_about_too_few_steps_or_unknown_numbers():
    assert judged([0, 1], [1.0, 2.0], COST) is None
    assert judged(range(5), [None, None, None, 1.0, 2.0], COST) is None


def test_a_run_ends_where_its_numbers_overflow():
    def frame(k, places):
        return Frame(k, "A step.", [dots(places)], [("1", "a"), ("2", "b")], {})

    def raises():
        yield frame(0, [[0, 0]])
        yield frame(1, [[1, 1]])
        raise Diverged(2, "the largest weight", 4e40)

    frames, broke = until(raises())
    assert len(frames) == 2
    told = ending("twice", "smallest", SimpleNamespace(), frames, broke)
    assert told["title"] == "Diverged at step 2" and "4·10⁴⁰" in told["says"]
    frames, broke = until(frame(k, [[10.0**k, np.inf if k == 3 else 0]]) for k in range(6))
    assert len(frames) == 3 and broke.step == 3


# ---- The limits of the theory, each against the run itself


@pytest.mark.parametrize("seed", [0, 1])
def test_boosting_turns_at_a_rate_of_two(seed):
    """What a tree explains is multiplied by 1 − ν, so the training error falls while ν < 2."""
    for rate, falls in ((1.9, True), (2.1, False)):
        frames, told = run_of("curves", "boosting", rate=rate, data_seed=seed)
        error = [one.marks["distance"]["to the points"] for one in frames]
        assert (np.diff(error) <= 1e-12).all() == falls
        assert told["limit"]["inside"] == falls and told["limit"]["most"] == 2


def test_the_step_of_a_sampler_turns_at_two_over_the_root_of_the_curvature():
    for method in ("langevin", "rolling"):
        _, told = run_of("sampling", method, hill="ridge")
        # The covariance is 0.8 [[1, 0.95], [0.95, 1]], so its narrow side has the variance 0.04.
        assert told["limit"]["most"] == pytest.approx(2 * np.sqrt(0.04), rel=1e-3)
    assert stable_leapfrog([[25.0]]) == pytest.approx(0.4)
    # Leapfrog on x²·25/2, step by step.
    for size, bounded in ((0.39, True), (0.41, False)):
        x, v = 1.0, 0.0
        for _ in range(400):
            v -= size / 2 * 25 * x
            x += size * v
            v -= size / 2 * 25 * x
        assert (abs(x) < 10) == bounded


@pytest.mark.parametrize("inertia", [0.2, 0.5, 0.7298, 0.9])
def test_the_swarm_turns_where_poli_says(inertia):
    """For equal pulls: c1 + c2 < 24 (1 − ω²) / (7 − 5 ω)."""
    edge = 24 * (1 - inertia**2) / (7 - 5 * inertia) / 2
    assert radius(moments(inertia, 0.999 * edge, 0.999 * edge)) < 1
    assert radius(moments(inertia, 1.001 * edge, 1.001 * edge)) > 1


def test_the_controller_stands_as_long_as_the_spectral_radius_is_below_one():
    from labs.balance import Driver, ride

    for late in range(6):
        edge = radius(closed_loop(late, 0.1))
        _, told = run_of("balance", "formula", late=late)
        assert told["limit"]["inside"] == (edge < 1)
        # A pole that is hardly tilted comes back, or the tilt grows.
        start = np.array([[0.0], [0.0], [1e-6], [0.0]])
        path, _ = ride(Driver(), start, 8.0, late)
        assert (abs(path[-1, 2, 0]) < 1e-6) == (edge < 1), late


def test_every_watched_number_is_there():
    """The names in the table are those of the charts, or nothing would ever be said."""
    for name in WATCHED:
        lab, _, method = name.partition("/")
        assert lab in LABS and (not method or method in LABS[lab].methods), name
    for name in LIMITS:
        lab, method = name.split("/")
        assert method in LABS[lab].methods


def test_a_dial_takes_what_its_ends_say():
    dial = Dial("rate", "Rate", 0.1, 0.01, 1, most=3)
    assert dial.ends == (0.01, 3) and dial.reason
    for lab in LABS.values():
        for one in (*lab.settings, *(s for m in lab.methods.values() for s in m.settings)):
            if isinstance(one, Dial):
                least, most = one.ends
                assert least <= one.low <= one.value <= one.high <= most, one
