"""The lab "Bits that breed": known running times, exact answers, and what its examples say."""

import math
from itertools import islice, product
from types import SimpleNamespace

import numpy as np
import pytest

from labs import genes
from labs.genes import Search, Task
from labs.lab import Choice

LAB = genes.GENES


def settings(method, **other):
    dials = (*LAB.settings, *LAB.methods[method].settings)
    usual = {
        one.name: next(iter(one.options)) if isinstance(one, Choice) else one.value for one in dials
    }
    return SimpleNamespace(**(usual | other))


def rounds(method, seed=0, **other):
    s = settings(method, **other)
    task = Task(s.task, s.blocks, s.order == "scattered", s.seed)
    search = Search(task, np.random.default_rng(seed), s.tries)
    return search, genes.WAYS[method](search, s)


def test_the_best_row_is_the_best_of_all():
    """Against every row there is."""
    every = np.array(list(product([False, True], repeat=12)))
    for name in ("bag", "trap", "ridge"):
        for seed in range(5):
            task = Task(name, 3, True, seed)
            values = task.values(every)
            assert values.max() == task.most == task.values(task.goal[None])[0]


def test_a_block_is_a_trap():
    task = Task("trap", 1, False, 0)
    rows = [[0, 0, 0, 0], [0, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 1], [1, 1, 1, 1]]
    assert task.values(rows).tolist() == [3, 2, 1, 0, 4]


def times(task, blocks, count):
    found = []
    for seed in range(count):
        search, course = rounds("single", seed, task=task, blocks=blocks, tries=10**6)
        next(one for one in course if search.over)
        found.append(search.found)
    return np.mean(found), np.std(found) / math.sqrt(count)


def test_one_and_its_child_need_as_long_as_the_theory_says():
    """Böttcher, Doerr and Neumann 2010, for one right bit after the other: exactly
    ((1 - p)^(1 - n) - (1 - p)) / (2 p²) tries. And e·n·ln(n) - 1.893·n for the picture."""
    mean, off = times("ridge", 8, 150)
    n, p = 32, 1 / 32
    assert mean == pytest.approx(((1 - p) ** (1 - n) - (1 - p)) / (2 * p * p), abs=4 * off)
    mean, off = times("picture", 8, 150)
    n = 64
    assert mean == pytest.approx(math.e * n * math.log(n) - 1.893 * n, abs=4 * off + 0.05 * mean)


def test_children_take_each_bit_from_a_parent():
    rng = np.random.default_rng(1)
    rows, values = np.array([[False] * 20, [True] * 20]), np.array([1.0, 1.0])
    born, _other = genes._children(rng, rows, values, 2000, "one")
    changes = (born[:, 1:] != born[:, :-1]).sum(axis=1)
    # One cut: at most one change from one parent to the other.
    assert changes.max() == 1
    born, _other = genes._children(rng, rows, values, 2000, "even")
    # Half of the pairs are the same parent twice. In the others every bit is drawn by itself.
    mixed = born[(born.sum(axis=1) > 0) & (born.sum(axis=1) < 20)]
    assert len(mixed) / 2000 == pytest.approx(0.5, abs=0.05)
    assert mixed.mean() == pytest.approx(0.5, abs=0.02)


def test_the_chances_move_as_published():
    search, course = rounds("vector", task="ridge", rate=0.2)
    one, two = next(course), next(course)
    best = one.rows[np.argmax(one.values)]
    assert two.chances == pytest.approx(0.8 * 0.5 + 0.2 * best)
    search, course = rounds("margins", task="ridge", members=40)
    one, two = next(course), next(course)
    better = one.rows[np.argsort(-one.values, kind="stable")[:20]]
    assert two.chances == pytest.approx(np.clip(better.mean(axis=0), 1 / 32, 31 / 32))
    search, course = rounds("compact", task="picture", members=50, together=2)
    before = next(course)
    after = next(course)
    a, b = before.rows
    step = after.chances - before.chances
    assert step[a == b] == pytest.approx(0)
    winner = a if before.values[0] >= before.values[1] else b
    assert step[a != b] == pytest.approx(np.where(winner[a != b], 0.02, -0.02))


def test_a_changed_bit_rests():
    search, course = rounds("tabu", task="trap", rest=5, together=2000)
    rows = np.array(next(course).rows)
    changed = [int(np.flatnonzero(a != b)[0]) for a, b in zip(rows, rows[1:], strict=False)]
    assert (np.sum(rows[1:] != rows[:-1], axis=1) == 1).all()
    # Unless it beats all before it, and that is rare: hardly any bit comes back within five rounds.
    soon = [k for k in range(5, len(changed)) if changed[k] in changed[k - 5 : k]]
    assert len(soon) <= 2


def test_groups_that_are_in_the_data_are_found():
    """Rows out of blocks that are all zeros or all ones, and bits that go alone."""
    rng = np.random.default_rng(2)
    rows = np.repeat(rng.random((800, 3)) < 0.5, 4, axis=1)
    rows = np.concatenate([rows, rng.random((800, 4)) < 0.5], axis=1)
    order = rng.permutation(16)
    found = {frozenset(int(order[i]) for i in group) for group in genes.together(rows[:, order])}
    wanted = {frozenset(range(4 * k, 4 * k + 4)) for k in range(3)} | {
        frozenset([k]) for k in range(12, 16)
    }
    assert found == wanted


def test_the_network_finds_what_depends_on_what():
    """A chain in which every bit is mostly like the one before, and two that decide a third."""
    rng = np.random.default_rng(3)
    rows = np.zeros((3000, 7), dtype=bool)
    rows[:, 0] = rng.random(3000) < 0.5
    for k in range(1, 4):
        rows[:, k] = rows[:, k - 1] ^ (rng.random(3000) < 0.15)
    rows[:, 4:6] = rng.random((3000, 2)) < 0.5
    rows[:, 6] = rng.random(3000) < 0.1 + 0.4 * rows[:, 4] + 0.4 * rows[:, 5]
    parents = genes.network(rows)
    pairs = {frozenset((i, j)) for i, some in enumerate(parents) for j in some}
    assert {frozenset(p) for p in [(0, 1), (1, 2), (2, 3), (4, 6), (5, 6)]} <= pairs
    assert len(pairs) <= 6
    # No circles: somebody without open parents can always be found.
    done = set()
    while len(done) < 7:
        ready = [i for i in range(7) if i not in done and done.issuperset(parents[i])]
        assert ready
        done.update(ready)


def test_cooling_ends_at_a_hundredth():
    search, course = rounds("cooling", task="bag", warm=2, tries=3000)
    warm = [float(one.facts["Temperature"]) for one in islice(course, 200) if not search.found]
    start = 2 * search.task.most / 32
    assert warm[0] == pytest.approx(start, rel=0.15)
    assert warm[-1] == pytest.approx(start / 100, rel=0.3)


ENDS = [
    ("genetic", "trap", "near", 1, 94),
    ("genetic", "trap", "scattered", 0, 89),
    ("linkage", "trap", "scattered", 10, 100),
    ("arrows", "trap", "scattered", 10, 100),
    ("tabu", "trap", "scattered", 9, 100),
    ("vector", "trap", "near", 0, 88),
    ("chance", "bag", "near", 0, 95),
    ("memetic", "picture", "near", 10, 100),
]


@pytest.mark.parametrize(("method", "task", "order", "found", "percent"), ENDS)
def test_the_examples_say_how_many_seeds_find_it(method, task, order, found, percent):
    there, _tries, part = genes.ends(method, settings(method, task=task, order=order))
    assert there == found and round(100 * part) == pytest.approx(percent, abs=1)
