"""The lab "An arms race": sorting networks against real sorting, the known best ones, the chase
against a chase by hand, and what the examples say."""

from itertools import permutations
from types import SimpleNamespace

import numpy as np
import pytest

from labs import arms
from labs.arms import HIDDEN, INPUTS, MOVES, SIZE, Groups, Sorting
from labs.lab import Choice

LAB = arms.ARMS
# The network of Floyd for eight numbers. Nobody can do it with fewer than 19 comparators.
EIGHT = [
    (0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (1, 2), (5, 6),
    (0, 4), (3, 7), (1, 5), (2, 6), (1, 4), (3, 6), (2, 4), (3, 5), (3, 4),
]  # fmt: skip


def settings(method, **other):
    dials = (*LAB.settings, *LAB.methods[method].settings)
    usual = {
        one.name: next(iter(one.options)) if isinstance(one, Choice) else one.value for one in dials
    }
    return SimpleNamespace(**(usual | other))


def sorts(net, numbers):
    now = list(numbers)
    for a, b in net:
        if now[a] > now[b]:
            now[a], now[b] = now[b], now[a]
    return now


def test_the_network_of_floyd_sorts_everything():
    assert len(EIGHT) == arms.FEWEST[8]
    assert arms.wrong(EIGHT, arms.wires(8)) == 0
    assert all(arms.used(EIGHT, arms.wires(8)))
    for k in range(19):
        assert arms.wrong(EIGHT[:k] + EIGHT[k + 1 :], arms.wires(8)) > 0


def test_all_tests_at_once_are_the_same_as_one_by_one():
    rng = np.random.default_rng(0)
    for _ in range(5):
        net = [tuple(sorted(rng.choice(6, 2, replace=False).tolist())) for _ in range(9)]
        bad = arms.wrong(net, arms.wires(6))
        for t in range(64):
            out = sorts(net, [t >> k & 1 for k in range(6)])
            assert bool(bad >> t & 1) == (out != sorted(out))


def test_who_sorts_zeros_and_ones_sorts_everything():
    s = settings("all", wires="six", long=14)
    one = Sorting("all", s, 3)
    while not one.done:
        last = one.step()
    assert min(last.left) == 0
    keep = arms.used(last.best, one.start)
    small = [pair for pair, real in zip(last.best, keep, strict=True) if real]
    for numbers in permutations(range(6)):
        assert sorts(small, numbers) == list(range(6))


def test_tests_as_bits_and_back():
    tests = np.random.default_rng(1).integers(64, size=(7, 5))
    numbers = arms.masks(tests, 6)
    table = arms.bits(numbers, 6)
    for number, row, has in zip(numbers, tests, table, strict=True):
        assert number == sum(1 << t for t in set(row.tolist()))
        assert set(np.flatnonzero(has)) == set(row.tolist())


@pytest.mark.parametrize("method", ["foes", "store", "sample", "all"])
def test_nobody_gets_worse_on_the_tests_it_was_asked(method):
    s = settings(method, tests=20)
    one, asks, seen = Sorting(method, s, 2), None, []
    asks = one.asks

    def spy():
        seen.append(asks())
        return seen[-1]

    one.asks = spy
    for _ in range(6):
        before = list(one.bad)
        one.step()
        tests, _foes = seen[-1]
        for old, new, m in zip(before, one.bad, tests, strict=True):
            assert (new & m).bit_count() <= (old & m).bit_count()
        assert one.bad == [arms.wrong(net, one.start) for net in one.nets]


def test_every_question_is_counted():
    for method, each in (("all", 256), ("sample", 2 * 30), ("foes", 3 * 30), ("chance", 256)):
        one = Sorting(method, settings(method), 1)
        one.step()
        assert one.asked == arms.SIDE**2 * each


def test_a_chase_by_hand():
    """Without any network both go straight on. The hunter drives to the right, the prey upwards."""
    still = np.zeros((1, SIZE))
    lived, way = arms.chase(still, still, tracks=True)
    assert SIZE == HIDDEN * INPUTS + HIDDEN + 1
    assert lived[0] == 1
    assert way[10, 0, 0] == pytest.approx([-0.55 + 0.3, 0], abs=1e-6)
    assert way[10, 1, 0] == pytest.approx([0.25, 0.24], abs=1e-6)
    assert np.hypot(*way[-1, 0, 0]) == pytest.approx(1)

    # One that turns towards the other: what is on the left counts, times a lot.
    after = np.zeros((1, SIZE))
    after[0, 1], after[0, HIDDEN * INPUTS] = 5, 5
    lived, way = arms.chase(after, still, tracks=True)
    assert lived[0] < 1
    end = round(lived[0] * MOVES)
    gap = np.linalg.norm(way[:, 0, 0] - way[:, 1, 0], axis=1)
    assert gap[end] < arms.CAUGHT
    assert (gap[:end] >= arms.CAUGHT).all()


def test_with_a_memory_the_rivals_are_old_champions():
    s = settings("past", members=12, rivals=6)
    one = Groups("past", s, 5)
    for _ in range(4):
        one.told(arms.chase(*one.pairs()))
    old = {tuple(x) for x in one.past[1]}
    assert {tuple(x) for x in one.rivals(0)} <= old
    assert tuple(one.rivals(0)[0]) == tuple(one.past[1][-1])


def test_a_memory_helps_the_hunters():
    share = {}
    for method in ("chase", "past"):
        runs = arms.races(method, settings(method), range(12))
        share[method] = np.mean([arms.against_the_past(arms.tournament(*run))[0] for run in runs])
    assert share["past"] > share["chase"] + 0.08


def test_the_examples_say_how_many_questions_it_takes():
    big = {"wires": "ten", "long": 36, "budget": 20}
    few = arms.ends("sample", settings("sample", tests=60, **big))
    every = arms.ends("all", settings("all", **big))
    assert few[0] == every[0] == arms.OTHERS
    assert few[1] == pytest.approx(6.26, abs=0.02)
    assert every[1] == pytest.approx(13.27, abs=0.02)
    assert arms.ends("chance", settings("chance", budget=1))[0] == 0
