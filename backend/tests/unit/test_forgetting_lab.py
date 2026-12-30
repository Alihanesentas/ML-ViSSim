"""The lab "What is forgotten": the slopes, the case in which holding the weights together is exact,
and what the examples say."""

from types import SimpleNamespace

import numpy as np
import pytest

from labs import forgetting
from labs.flat import Flat, Steps, chances
from labs.lab import Choice
from labs.slopes import Adam, Layers

LAB = forgetting.FORGETTING


def settings(method, **other):
    dials = (*LAB.settings, *LAB.methods[method].settings)
    usual = {
        one.name: next(iter(one.options)) if isinstance(one, Choice) else one.value for one in dials
    }
    return SimpleNamespace(**(usual | other))


def ends(method, seeds, **other):
    """How far it is off at the end on all pieces, in the middle of some seeds."""
    found = []
    for seed in range(seeds):
        s = settings(method, seed=seed, **other)
        old = getattr(s, "where", "old") == "old"
        _, told, _ = forgetting._run(
            method,
            s.world,
            s.pieces,
            s.steps,
            s.seed,
            10.0 ** getattr(s, "strength", 0),
            getattr(s, "much", 0),
            old,
        )
        found.append(told[-1][3].mean())
    return float(np.median(found))


def test_the_slopes_are_those_of_the_other_program():
    """`Layers` gets its slopes in another way, one value after the other."""
    rng = np.random.default_rng(3)
    flat, other = Flat((4, 6, 5, 3), rng), Layers((4, 6, 5, 3), rng)
    for weight, part in zip(
        other.weights, [one for pair in flat.parts() for one in pair], strict=True
    ):
        weight.data = part.copy()
    x, y = rng.normal(size=(7, 4)), rng.integers(0, 3, 7)
    one, two = Steps(len(flat.w), 0.01), Adam(other.weights, 0.01)
    for _ in range(3):
        loss = -other(x).log_chances()[np.arange(7), y].mean()
        seen = flat.through(x)
        pull = (chances(seen[-1]) - np.eye(3)[y]) / 7
        slope = flat.slopes(seen, pull)
        rows = flat.slopes(seen, pull, "rows")
        assert rows.sum(axis=0) == pytest.approx(slope, abs=1e-14)
        assert (rows**2).sum(axis=0) == pytest.approx(flat.slopes(seen, pull, "squares"), abs=1e-14)
        two.step(loss)
        assert np.concatenate([w.slope.ravel() for w in other.weights]) == pytest.approx(
            slope, abs=1e-13
        )
        flat.w = flat.w + one.step(slope)
        assert np.concatenate([w.data.ravel() for w in other.weights]) == pytest.approx(
            flat.w, abs=1e-12
        )


def test_the_slope_for_what_goes_in():
    rng = np.random.default_rng(4)
    net, x = Flat((3, 5, 2), rng), rng.normal(size=(1, 3))
    pull = np.array([[0.3, -1.2]])
    found = net.slopes(net.through(x), pull, "input")[0]
    h = 1e-6
    for k, step in enumerate(h * np.eye(3)):
        assert found[k] == pytest.approx(
            ((net(x + step) - net(x - step)) @ pull.T).item() / (2 * h), abs=1e-8
        )


def test_without_hidden_neurons_the_whole_table_forgets_nothing():
    """The cost of a straight model is a bowl. Its bend and its lowest place say everything,
    so one piece after the other ends where all of them together do. The diagonal alone does not."""
    rng = np.random.default_rng(0)
    world = forgetting.Curve(settings("table"), rng)
    net = Flat((3, 1), rng)
    count = len(net.w)
    pieces = [(rng.normal(size=(8, 3)), rng.normal(size=(8, 1))) for _ in range(4)]

    def one_after_the_other(way):
        w, hold = np.zeros(count), 1e-3 * np.eye(count)
        for x, y in pieces:
            wide = np.column_stack([x, np.ones(len(x))])
            bend = world.bends(net, x, way)
            bend = bend if way == "rows" else np.diag(bend)
            exact = 2 * wide.T @ wide / len(x)
            if way == "rows":
                assert bend == pytest.approx(exact, abs=1e-12)
            pull = 2 * wide.T @ y[:, 0] / len(x)
            w = np.linalg.solve(exact + hold, pull + hold @ w)
            hold = hold + bend
        return w

    wide = np.concatenate([np.column_stack([x, np.ones(len(x))]) for x, _ in pieces])
    y = np.concatenate([y for _, y in pieces])[:, 0]
    together = np.linalg.solve(2 * wide.T @ wide / 8 + 1e-3 * np.eye(count), 2 * wide.T @ y / 8)
    assert one_after_the_other("rows") == pytest.approx(together, abs=1e-10)
    assert np.abs(one_after_the_other("squares") - together).max() > 0.01


def test_nothing_is_forgotten_before_the_second_piece():
    frames = list(LAB.methods["plain"].run(settings("plain")))
    first = [f for f in frames if f.step <= 500]
    assert all(f.scores[1][0] == "0.0 %" for f in first)
    assert float(frames[-1].scores[1][0].split()[0]) > 50


@pytest.mark.parametrize(
    ("method", "other", "off", "about"),
    [
        ("plain", {}, 0.83, 0.25),
        ("important", {}, 0.21, 0.09),
        ("table", {}, 0.13, 0.06),
        ("kept", {}, 0.10, 0.03),
        ("answers", {}, 0.05, 0.02),
        ("answers", {"where": "new"}, 0.73, 0.25),
    ],
)
def test_the_examples_say_how_much_is_lost(method, other, off, about):
    assert ends(method, 9, **other) == pytest.approx(off, abs=about)


@pytest.mark.parametrize(
    ("method", "strength", "right", "about"),
    [("plain", 0, 0.19, 0.03), ("important", 3, 0.42, 0.1), ("kept", 0, 0.87, 0.04)],
)
def test_springs_do_not_help_to_tell_all_digits_apart(method, strength, right, about):
    """As van de Ven and Tolias (2019) found: here only what is shown again helps."""
    more = {"strength": strength} if method == "important" else {}
    off = ends(method, 3, world="digits", pieces=5, steps=250, **more)
    assert 1 - off == pytest.approx(right, abs=about)
