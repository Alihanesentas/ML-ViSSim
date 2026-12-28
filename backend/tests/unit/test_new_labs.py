"""The odd points, words, forecasts and PPO against other programs, simulation and slopes."""

import numpy as np
import pytest
from scipy.optimize import least_squares
from sklearn.covariance import MinCovDet
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import LocalOutlierFactor
from test_lab_methods import frames, settings

from labs import forecast, meaning, unusual, world
from labs.slopes import Value

# ---- Odd ones out


@pytest.mark.parametrize("k", [1, 5, 20])
def test_the_outlier_factor_is_that_of_scikit_learn(k):
    x, _ = unusual.make(settings("unusual", "local"))
    strange, plane = unusual.outlier_factor(*unusual.neighbours(x, unusual.GRID, k), k)
    theirs = LocalOutlierFactor(n_neighbors=k, novelty=True).fit(x)
    assert strange == pytest.approx(-theirs.negative_outlier_factor_)
    assert plane == pytest.approx(-theirs.score_samples(unusual.GRID))


@pytest.mark.parametrize("shape", ["clouds", "ring", "one"])
def test_the_forest_judges_like_that_of_scikit_learn(shape):
    """The trees are drawn by lot, so with many of them both have to come to the same."""
    s = settings("unusual", "forest", shape=shape)
    x, _ = unusual.make(s)
    rng, total = np.random.default_rng(1), np.zeros(len(x))
    for _ in range(400):
        sample = x[rng.choice(len(x), 64, replace=False)]
        total += unusual._tree(sample, x, rng, 6)[0]
    ours = 2 ** (-total / 400 / unusual.usual_depth(64))
    theirs = (
        -IsolationForest(n_estimators=400, max_samples=64, random_state=0).fit(x).score_samples(x)
    )
    assert np.abs(ours - theirs).max() < 0.03
    # On the ring all points are much alike, and scikit-learn agrees with itself only to 0.975.
    assert np.corrcoef(ours, theirs)[0, 1] > 0.95


def test_the_robust_gaussian_finds_the_closest_points():
    s = settings("unusual", "gaussian", shape="one", odd=40, trusted=0.75)
    x, odd = unusual.make(s)
    last = list(unusual.gaussian(s))[-1]
    rings = next(one for one in last.layers if one["kind"] == "lines")["paths"]
    middle = np.mean(rings[0][:-1], axis=0)
    theirs = MinCovDet(support_fraction=0.75, random_state=0).fit(x)
    assert middle == pytest.approx(theirs.raw_location_, abs=0.03)
    assert last.say.startswith("The same points are trusted")


def test_the_order_is_the_area_under_the_curve():
    rng = np.random.default_rng(0)
    strange, odd = rng.integers(0, 9, 80) + 0.0, rng.random(80) < 0.3
    assert unusual.order(strange, odd) == pytest.approx(roc_auc_score(odd, strange))


def test_what_the_examples_of_the_odd_points_say():
    def score(method, **other):
        return frames("unusual", method, **other)[1][-1].marks["in the right order"]["this method"]

    assert score("local") > 0.95 > score("gaussian")
    wide = {"shape": "one", "odd": 60}
    assert score("gaussian", **wide, trusted=0.6) > score("gaussian", **wide, trusted=1) + 0.03
    # The middle of the ring is the most usual place of all for a single Gaussian.
    x, odd = unusual.make(settings("unusual", "gaussian", shape="ring"))
    far = unusual.distance(np.zeros((1, 2)), x[~odd].mean(axis=0), np.cov(x[~odd].T))
    assert far < 0.1 and np.linalg.norm(x[~odd], axis=1).min() > 0.9


# ---- Words


def test_the_slopes_of_a_word_are_the_measured_ones():
    rng = np.random.default_rng(0)
    parts = [rng.normal(size=shape) for shape in ((4, 5), (4, 5), (4, 3, 5))]
    _, *found = meaning.slopes(*parts)
    for k, part in enumerate(parts):
        for place in [(0, 0), (3, 4)] if part.ndim == 2 else [(0, 0, 0), (3, 2, 4)]:
            ends = []
            for step in (1e-6, -1e-6):
                moved = [one.copy() for one in parts]
                moved[k][place] += step
                ends.append(meaning.slopes(*moved)[0])
            # The cost is an average over the examples, the slope that of each one.
            measured = (ends[0] - ends[1]) / 2e-6 * len(part)
            assert found[k][place] == pytest.approx(measured, abs=1e-7)


def test_pairs_and_surprise_are_what_counting_by_hand_gives():
    text = [np.array([0, 1, 2]), np.array([1, 0])]
    found = sorted(map(tuple, meaning.pairs(text, 1).tolist()))
    assert found == [(0, 1), (0, 1), (1, 0), (1, 0), (1, 2), (2, 1)]
    counts = np.array([[0, 2.0], [2, 4]])
    assert meaning.surprise(counts)[0, 1] == pytest.approx(np.log(2 * 8 / (2 * 6)))
    assert meaning.surprise(counts)[1, 1] == 0


def test_the_riddles_do_not_solve_themselves():
    rng = np.random.default_rng(0)
    assert len(meaning.RIDDLES) == 24
    by_lot = [meaning.solved(rng.normal(size=(20, 16))).mean() for _ in range(50)]
    assert np.mean(by_lot) < 0.15


def test_what_the_examples_of_the_words_say():
    def last(method, **other):
        return frames("meaning", method, **other)[1][-1].marks["right"]

    assert last("skip")["riddles"] == 1
    little = last("skip", sentences=100)
    assert little["riddles"] < 0.4 and little["beside their kind"] > 0.6
    assert last("skip", size=2)["riddles"] < 0.5
    assert last("counting")["riddles"] > 0.6


# ---- Forecasts


@pytest.mark.parametrize(("p", "q"), [(1, 0), (0, 1), (2, 1), (1, 2)])
def test_an_arma_model_is_fitted_as_well_as_scipy_does(p, q):
    s = settings("forecast", "arima")
    w = np.convolve(forecast.make(s), forecast.backwards(0, True), "valid")
    at, off = forecast.fit(w, p, q)
    begin = np.append(w.mean(), np.zeros(p + q))
    theirs = least_squares(lambda v: forecast.surprises(w, v[None], p, q)[0], begin, xtol=1e-12)
    assert off @ off <= 2 * theirs.cost * (1 + 1e-6)
    assert off == pytest.approx(forecast.surprises(w, at[None], p, q)[0])


def test_echoes_alone_are_plain_least_squares():
    w = np.random.default_rng(0).normal(size=80).cumsum() * 0.3
    known = np.column_stack([np.ones(78), w[1:-1], w[:-2]])
    exact = np.linalg.lstsq(known, w[2:], rcond=None)[0]
    assert forecast.fit(w, 2, 0)[0] == pytest.approx(exact, abs=1e-6)


def test_a_long_series_gives_back_its_own_settings():
    push, w = np.random.default_rng(0).normal(size=6000), np.zeros(6000)
    for t in range(1, 6000):
        w[t] = 0.3 + 0.6 * w[t - 1] + push[t] + 0.4 * push[t - 1]
    assert forecast.fit(w, 1, 1)[0] == pytest.approx([0.3, 0.6, 0.4], abs=0.05)


def test_the_doubt_of_arima_is_that_of_many_futures():
    """The same model goes on 20,000 times with new surprises."""
    rng, at = np.random.default_rng(0), np.array([0.1, 0.5, 0.4])
    past, off = np.sin(np.arange(40)) + np.arange(40) / 9, rng.normal(size=30)
    lags, ahead, many = forecast.backwards(1, True), 15, 20_000
    guess, unsure = forecast.go_on(past, at, off, lags, 1, ahead)
    spread = np.sqrt(off @ off / (30 - 3))
    echo = -np.convolve([1, -0.5], lags)[1:]
    series = np.tile(past, (many, 1))
    push = np.concatenate([np.tile(off, (many, 1)), spread * rng.normal(size=(many, ahead))], 1)
    for h in range(ahead):
        new = 0.1 + series[:, ::-1][:, : len(echo)] @ echo
        new += push[:, 30 + h] + 0.4 * push[:, 29 + h]
        series = np.column_stack([series, new])
    assert series[:, 40:].mean(axis=0) == pytest.approx(guess, abs=0.05 * unsure.max())
    assert series[:, 40:].std(axis=0) == pytest.approx(unsure, rel=0.03)


def test_the_doubt_of_smoothing_is_that_of_many_futures():
    s = settings("forecast", "smoothing", weights="set", moments=72, ahead=24)
    found = forecast._apart(np.array([[s.level, s.slope, s.again]]))
    past = forecast.make(s)[:43]
    first = list(forecast.smoothing(s))[0]
    level, slope, season, off = forecast.smooth(past, found)
    rng, many = np.random.default_rng(0), 20_000
    level, slope, season = np.tile(level, many), np.tile(slope, many), np.tile(season, (many, 1))
    seen = []
    for t in range(43, 67):
        push = np.sqrt((off**2).mean()) * rng.normal(size=many)
        seen.append(level + slope + season[:, t % 12] + push)
        level, slope = level + slope + found[0, 0] * push, slope + found[0, 1] * push
        season[:, t % 12] += found[0, 2] * push
    band = next(one for one in first.layers if one["kind"] == "band")
    wide = (np.array(band["high"]) - np.array(band["low"]))[1:] / 2 / forecast.SURE
    assert np.std(seen, axis=1) == pytest.approx(wide, rel=0.03)


def test_the_weights_of_smoothing_are_the_best_there_are():
    y = forecast.make(settings("forecast", "smoothing"))
    ours = (forecast.smooth(y, forecast.best_weights(y)[None])[3] ** 2).sum()
    parts = np.random.default_rng(0).random((4000, 3))
    others = (forecast.smooth(y, forecast._apart(parts))[3] ** 2).sum(axis=1)
    assert ours <= others.min() * 1.001


def test_what_the_examples_of_the_forecasts_say():
    def last(method, **other):
        frame = frames("forecast", method, **other)[1][-1]
        inside = float(frame.facts["Truth within the band"].split(" ")[0])
        return float(frame.scores[0][0]), float(frame.scores[1][0]), inside

    assert last("arima")[0] < last("arima")[1]
    jump = {"jump": 4, "ahead": 6}
    assert last("smoothing", **jump)[0] < 0.6 * last("regression", **jump)[0]
    assert last("regression", echo=0.95)[2] < 80
    assert last("regression", echo=0)[2] == pytest.approx(95, abs=2)


# ---- PPO


@pytest.mark.parametrize("clip", [0.05, 0.2, 1])
def test_the_clipped_loss_has_the_measured_slope(clip):
    rng = np.random.default_rng(0)
    new, old, better = Value(rng.normal(size=9)), rng.normal(size=9), rng.normal(size=9)
    loss = world.clipped(new, old, better, clip)
    loss.back()
    ratio = np.exp(new.data - old)
    known = np.minimum(ratio * better, np.clip(ratio, 1 - clip, 1 + clip) * better)
    assert loss.data == pytest.approx(-known.mean())
    for k in range(9):
        ends = [
            world.clipped(Value(new.data + step * (np.arange(9) == k)), old, better, clip).data
            for step in (1e-6, -1e-6)
        ]
        assert new.slope[k] == pytest.approx((ends[0] - ends[1]) / 2e-6, abs=1e-6)


def test_ppo_finds_a_good_way_from_several_seeds():
    for seed in range(4):
        mark = frames("world", "ppo", seed=seed)[1][-1].marks["worth of its way"]
        assert mark["now"] > 0.6 * mark["best possible"]
