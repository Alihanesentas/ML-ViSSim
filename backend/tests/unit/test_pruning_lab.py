"""The lab "Cutting a network down": the bend of the cost, what a cut may do, and what the examples
say."""

from types import SimpleNamespace

import numpy as np
import pytest

from labs import pruning
from labs.flat import Flat, chances
from labs.lab import Choice

LAB = pruning.PRUNING


def settings(method, **other):
    dials = (*LAB.settings, *LAB.methods[method].settings)
    usual = {
        one.name: next(iter(one.options)) if isinstance(one, Choice) else one.value for one in dials
    }
    return SimpleNamespace(**(usual | other))


def rounds(method, **other):
    return list(pruning._rounds(method, settings(method, **other)))


def cost(net, w):
    x, y, *_ = pruning.data()
    return -np.log(chances(net(x, w))[np.arange(len(x)), y]).mean()


def test_the_harm_is_the_bend_of_the_cost():
    """Without hidden neurons the bend does not depend on the right answers, and the formula is
    exact. The other side is the cost itself, a little to the left and to the right."""
    rng = np.random.default_rng(0)
    net, h = Flat((64, 10), rng), 1e-3
    harm = pruning.by_harm(net, rng)
    for k in rng.choice(len(net.w), 12, replace=False):
        step = h * np.eye(len(net.w))[k]
        bend = (cost(net, net.w + step) - 2 * cost(net, net.w) + cost(net, net.w - step)) / h**2
        assert harm[k] == pytest.approx(bend * net.w[k] ** 2 / 2, rel=1e-4, abs=1e-9)


def test_the_harm_foretells_which_cut_costs_more():
    """In the network of the lab: single weights are cut, and the cost is measured again."""
    _, w = pruning._whole(0)
    rng = np.random.default_rng(1)
    net = Flat(pruning.SIZES, rng)
    net.w = w
    some = rng.choice(np.flatnonzero(~net.shifts), 150, replace=False)
    before = cost(net, w)
    real = [cost(net, np.where(np.arange(len(w)) == k, 0, w)) - before for k in some]

    def same_order(worth):
        order = [np.argsort(np.argsort(v)) for v in (worth[some], np.abs(real))]
        return np.corrcoef(order)[0, 1]

    assert same_order(pruning.by_harm(net, rng)) > 0.8
    assert same_order(pruning.by_harm(net, rng)) > same_order(pruning.by_size(net, rng)) + 0.2


@pytest.mark.parametrize("method", LAB.methods)
def test_what_is_cut_stays_cut(method):
    before = None
    for left, _just, w, mask, _good in rounds(method, rounds=5):
        net = Flat(pruning.SIZES, np.random.default_rng(0))
        free = ~net.shifts
        assert mask[free].sum() == round(left * free.sum())
        assert (w[mask == 0] == 0).all()
        assert before is None or (mask <= before).all()
        before = mask


def test_whole_neurons_go_whole():
    *_, (_, _, _, mask, _) = rounds("neurons", left=25, rounds=3)
    net = Flat(pruning.SIZES, np.random.default_rng(0))
    (into, _), _ = net.parts(mask)
    seen = into.sum(axis=0)
    # At most one of them is only partly there.
    assert ((seen > 0) & (seen < 64)).sum() <= 1 and (seen == 64).sum() == 8


def test_the_ticket_begins_where_it_began():
    start, _ = pruning._whole(0)
    for _, just, w, mask, _ in rounds("ticket", rounds=3):
        if just:
            assert (w == start * mask).all()


def at(method, share, seeds=4, **other):
    """How many digits are right when this share is left, after learning on."""
    found = []
    for seed in range(seeds):
        some = [
            (abs(np.log(r[0] / share)), r[4])
            for r in rounds(method, seed=seed, **other)
            if not r[1]
        ]
        found.append(min(some)[1])
    return float(np.mean(found))  # fmt: skip


def test_the_examples_say_how_much_is_enough():
    assert at("size", 0.2) == pytest.approx(0.96, abs=0.025)
    assert at("size", 1) == pytest.approx(0.98, abs=0.01)
    assert at("size", 0.1) == pytest.approx(0.89, abs=0.05)
    assert at("harm", 0.1) == pytest.approx(0.96, abs=0.025)
    assert at("chance", 0.1) == pytest.approx(0.78, abs=0.1)
    assert at("chance", 0.5) > 0.95


def test_the_start_of_the_ticket_does_not_matter_here():
    same = {"left": 5, "rounds": 4}
    assert at("ticket", 0.1, **same) == pytest.approx(at("fresh", 0.1, **same), abs=0.025)
    assert at("ticket", 0.1, **same) > at("chance", 0.1, **same) + 0.1


def test_the_smallest_first_rule_keeps_weights_that_never_learned():
    x, *_ = pruning.data()
    dark = np.repeat(x.mean(axis=0) < 0.01, pruning.NEURONS)
    found = {}
    for method in ("size", "harm"):
        mask = next(r[3] for r in rounds(method) if r[0] < 0.11)
        kept = mask[: 64 * pruning.NEURONS] > 0
        found[method] = dark[kept].mean()
    assert found["size"] > 0.2 and found["harm"] < 0.03
