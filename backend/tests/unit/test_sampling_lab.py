"""The lab "Walking a hill by chance": the hills, what every way must leave as it is, the error that
is known as a formula, and what the examples say."""

from types import SimpleNamespace

import numpy as np
import pytest

from labs import sampling
from labs.lab import Choice

LAB = sampling.SAMPLING
FAIR = ["metropolis", "corrected", "rolling", "gibbs", "swapping"]


def settings(method, **other):
    dials = (*LAB.settings, *LAB.methods[method].settings)
    usual = {
        one.name: next(iter(one.options)) if isinstance(one, Choice) else one.value for one in dials
    }
    return SimpleNamespace(**(usual | other))


@pytest.mark.parametrize("name", sampling.HILLS)
def test_the_slope_is_that_of_the_hill(name):
    hill, x, h = sampling.HILLS[name], np.random.default_rng(0).normal(size=(20, 2)), 1e-6
    for k, step in enumerate(h * np.eye(2)):
        assert hill.slope(x)[:, k] == pytest.approx(
            (hill.height(x + step) - hill.height(x - step)) / (2 * h), abs=1e-6
        )


def test_how_often_each_place_should_be_visited():
    def below(x, wide):
        """The part of a bell curve below each place, added up on a fine net."""
        net = np.linspace(-9 * wide, 9 * wide, 200_001)
        high = np.cumsum(np.exp(-0.5 * (net / wide) ** 2))
        return np.interp(x, net, high / high[-1])

    for name, wide in (("ridge", 0.8**0.5), ("banana", 0.8)):
        found, middle = sampling.right(name)
        assert found == pytest.approx(np.diff(below(sampling.BINS, wide)), abs=2e-3)
        assert middle == pytest.approx(0, abs=1e-6)
    found, middle = sampling.right("two")
    assert found[sampling.MIDDLES > 0].sum() == pytest.approx(0.7, abs=1e-3)
    assert middle == pytest.approx(0.4 * 1.2, abs=1e-3)


@pytest.mark.parametrize("method", FAIR)
def test_who_is_already_right_stays_right(method):
    """Walkers drawn from the hill itself are still spread like it after many moves."""
    rng, hill = np.random.default_rng(1), sampling.HILLS["ridge"]
    spread = np.linalg.inv(hill.bend)
    x = rng.multivariate_normal([0, 0], spread, 20_000)
    s = settings(method, size=0.3)
    every = sampling.WAYS[method](hill, x, s, rng)
    if method == "swapping":
        # The hot ones begin at the wrong heat and need a while.
        for _ in range(300):
            next(every)
    for _ in range(12):
        x, _ = next(every)
    assert np.cov(x.T) == pytest.approx(spread, abs=0.03)


@pytest.mark.parametrize("size", [0.2, 0.35])
def test_without_the_question_the_hill_gets_too_wide(size):
    """Along each main direction the spread of Langevin's walkers is 1 / (l (1 - h l / 2)). Here l
    is the bend and h half of the squared step."""
    rng, hill = np.random.default_rng(2), sampling.HILLS["ridge"]
    bends, ways = np.linalg.eigh(hill.bend)
    x = rng.multivariate_normal([0, 0], np.linalg.inv(hill.bend), 40_000)
    every = sampling.langevin(hill, x, SimpleNamespace(size=size), rng)
    for _ in range(300):
        x, _ = next(every)
    h = size**2 / 2
    wanted = 1 / (bends * (1 - h * bends / 2))
    assert (x @ ways).var(axis=0) == pytest.approx(wanted, rel=0.03)
    assert wanted[1] * bends[1] > (1.2 if size == 0.2 else 2)


def visits(method, **other):
    s = settings(method, walkers=100, **other)
    places, _ = sampling.walked(method, s)
    seen = places[max(len(places) // 10, 1) :, :, 0]
    return sampling.off(s.hill, seen), sampling.worth(seen), seen


@pytest.mark.parametrize(
    ("method", "other", "most"),
    [
        ("metropolis", {}, 0.07),
        ("rolling", {"hill": "ridge", "size": 0.25}, 0.06),
        ("gibbs", {"hill": "two"}, 0.06),
        ("swapping", {"hill": "two", "looks": 2000}, 0.06),
    ],
)
def test_the_visits_come_close_to_the_hill(method, other, most):
    assert visits(method, **other)[0] < most


def test_what_the_examples_say():
    rolled = np.mean([visits("rolling", hill="ridge", size=0.25, seed=k)[1] for k in range(3)])
    tried = np.mean([visits("metropolis", hill="ridge", seed=k)[1] for k in range(3)])
    assert 3 < rolled / tried < 9
    *_, last = LAB.methods["corrected"].run(settings("corrected", hill="two"))
    assert last.scores[0][0] == "70.0 %" and last.facts["On the right hill"].startswith("0.0 %")
    told = last.facts["By their own account worth as many independent draws"]
    assert int(told.split()[1]) == pytest.approx(6000, rel=0.15)
    assert visits("corrected", hill="two", begin="spread")[0] < 0.35
    s = settings("langevin", size=0.3)
    assert (np.abs(sampling.walked("langevin", s)[0][-1]) > 5).any(axis=1).mean() > 0.9
    s = settings("corrected", size=0.3)
    assert (np.abs(sampling.walked("corrected", s)[0][-1]) < 8).all()
    # Without chance they all stand on the peak.
    assert np.ptp(sampling.walked("downhill", settings("downhill"))[0][-1], axis=0).max() < 1e-3
