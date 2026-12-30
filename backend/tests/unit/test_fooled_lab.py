"""The lab "Fooling a network": the case in which the smallest change is known, what no attack may
do, and what the examples say."""

from types import SimpleNamespace

import numpy as np
import pytest

from labs import fooled
from labs.lab import Choice

LAB = fooled.FOOLED
ATTACKS = {
    "small": fooled.in_small_steps,
    "once": fooled.in_one_step,
    "border": fooled.nearest_border,
    "dots": fooled.dot_by_dot,
    "another": fooled.for_another,
    "chance": fooled.by_chance,
}


def settings(method, **other):
    dials = (*LAB.settings, *LAB.methods[method].settings)
    usual = {
        one.name: next(iter(one.options)) if isinstance(one, Choice) else one.value for one in dials
    }
    return SimpleNamespace(**(usual | other))


def attacked(method, want=None, **other):
    s = settings(method, **other)
    net = fooled.trained(s.net, s.seed)
    x, y = fooled.new_digits()
    return net, x, y, list(ATTACKS[method](net, x, y, want, s))


def right(net, x, y):
    return float((net(x).argmax(axis=1) == y).mean())


def test_without_hidden_neurons_the_smallest_change_is_known():
    """The borders are straight then. If all dots may change alike, the nearest one is as far as the
    lead over the other answer, divided by the sum of all differences between their weights."""
    net, x, y, steps = attacked("border", net="straight")
    table, _ = net.parts()[0]
    said, rows = net(x), np.arange(len(x))
    lead = said[rows, y][:, None] - said
    size = np.abs(table[:, :, None] - table[:, None, :]).sum(axis=0)[y]
    with np.errstate(divide="ignore", invalid="ignore"):
        far = np.where(np.arange(10) == y[:, None], np.inf, lead / size)
    least, other = far.min(axis=1), far.argmin(axis=1)
    good = lead.min(axis=1) >= 0
    way = np.sign(table[:, other] - table[:, y]).T
    assert (net(x + 0.999 * least[:, None] * way).argmax(axis=1) == y)[good].all()
    assert (net(x + 1.001 * least[:, None] * way).argmax(axis=1) != y)[good].all()
    # Nothing smaller helps. The attack comes close where black and white do not stop it.
    took = np.abs(steps[-1] - x).max(axis=1)
    assert (took[good] >= 0.999 * least[good]).all()
    assert np.median(took[good] / least[good]) < 1.35


@pytest.mark.parametrize("method", ATTACKS)
@pytest.mark.parametrize("want", [None, 8])
def test_no_attack_goes_further_than_allowed(method, want):
    net, x, y, steps = attacked(method, want)
    s = settings(method)
    for now in steps:
        assert now.min() >= 0 and now.max() <= 1
        if method == "dots":
            assert ((now != x).sum(axis=1) <= s.dots).all()
        elif method != "border":
            assert np.abs(now - x).max() <= s.most / 16 + 1e-12
    if want is not None and method not in ("chance", "another"):
        # With a wish it is this answer that comes more often.
        assert (net(steps[-1]).argmax(axis=1) == 8).mean() > 0.6


def test_the_dot_that_hurts_the_most():
    """The short way through the sums against the long one: every picture with one changed dot."""
    net, x, y, steps = attacked("dots", dots=1)
    for one in (0, 5, 17):
        tried = np.repeat(x[one][None], 128, axis=0)
        tried[np.arange(128), np.repeat(np.arange(64), 2)] = np.tile([0.0, 1.0], 64)
        sure = fooled.chances(net(tried))[:, y[one]]
        assert fooled.chances(net(steps[1][[one]]))[0, y[one]] == pytest.approx(sure.min())


@pytest.mark.parametrize(
    ("method", "net", "left", "about"),
    [
        ("small", "usual", 0.002, 0.03),
        ("chance", "usual", 0.91, 0.04),
        ("another", "usual", 0.02, 0.04),
        ("small", "hard", 0.44, 0.07),
    ],
)
def test_the_examples_say_how_many_are_left(method, net, left, about):
    found = []
    for seed in range(4):
        which, _, y, steps = attacked(method, net=net, seed=seed)
        found.append(right(which, steps[-1], y))
        assert right(which, steps[0], y) == pytest.approx(0.95 if net == "hard" else 0.98, abs=0.02)
    assert np.median(found) == pytest.approx(left, abs=about)


def test_the_examples_say_how_little_is_enough():
    for method, net, enough in (
        ("border", "usual", "1.5 shades"),
        ("dots", "usual", "2 dots"),
        ("dots", "hard", "1 dots"),
    ):
        found = []
        for seed in range(4):
            which, x, y, steps = attacked(method, net=net, seed=seed)
            told = fooled._enough(which, steps, x, y, None, method == "dots")
            found.append(float(told["Enough for half of them"].split()[0]))
        assert np.median(found) == pytest.approx(float(enough.split()[0]), abs=0.25)


def test_a_three_becomes_an_eight():
    net, _, y, steps = attacked("small", 8)
    assert (net(steps[-1]).argmax(axis=1) == 8)[y == 3].mean() > 0.9
    *_, last = LAB.methods["small"].run(settings("small", want="eight"))
    assert "the network says 8" in last.say
