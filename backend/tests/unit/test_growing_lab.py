"""The lab "Networks that grow": the published bookkeeping of NEAT and its running time, the slope
against small steps, and what the examples say."""

from itertools import islice
from types import SimpleNamespace

import numpy as np
import pytest

from labs import growing
from labs.growing import Book, Genome, Shape, Task
from labs.lab import Choice

LAB = growing.GROWING


def settings(method, **other):
    dials = (*LAB.settings, *LAB.methods[method].settings)
    usual = {
        one.name: next(iter(one.options)) if isinstance(one, Choice) else one.value for one in dials
    }
    return SimpleNamespace(**(usual | other))


def soft(x):
    return 1 / (1 + np.exp(-4.9 * x))


def test_a_small_network_by_hand():
    """x and y go into a hidden node, and it and x into the result."""
    book = Book(3)
    one = Genome.small(book, np.random.default_rng(0))
    new = book.node(1, book.out)
    one.kinds[new] = "sigmoid"
    one.links = {
        0: [0, book.out, 0.5, True],
        1: [1, book.out, 9.0, False],
        3: [1, new, 1.5, True],
        4: [new, book.out, -2.0, True],
        5: [0, new, -1.0, True],
    }
    at = np.array([[0.3, 0.7, 1], [1, 0, 1], [0, 1, 1]])
    x, y = at[:, 0], at[:, 1]
    assert one.answer(at) == pytest.approx(soft(0.5 * x - 2 * soft(1.5 * y - x)))
    assert one.hidden() == 1


def test_the_same_change_gets_the_same_number():
    """The history marks of Stanley and Miikkulainen 2002."""
    book = Book(3)
    a = book.node(0, 3)
    first = book.link(0, a), book.link(a, 3)
    b = book.node(1, 3)
    assert (book.node(0, 3), book.link(0, a), book.link(a, 3)) == (a, *first)
    assert b != a and len({book.link(1, b), *first}) == 3


def test_how_far_two_networks_are_apart():
    """δ = c₁·E/N + c₂·D/N + 0.4·W, and N is 1 for small ones."""
    book = Book(3)
    one, other = (Genome.small(book, np.random.default_rng(k)) for k in (1, 2))
    apart = np.mean([abs(one.links[k][2] - other.links[k][2]) for k in range(3)])
    assert one.far(other) == pytest.approx(0.4 * apart)
    new = book.node(0, 3)
    other.links[book.link(0, new)] = [0, new, 1.0, True]
    other.links[book.link(new, 3)] = [new, 3, 1.0, True]
    assert one.far(other) == pytest.approx(2 + 0.4 * apart) == other.far(one)


def test_what_only_the_better_parent_has_is_inherited():
    book, rng = Book(3), np.random.default_rng(3)
    good, bad = (Genome.small(book, rng) for _ in range(2))
    good.score, bad.score = 2, 1
    new = book.node(0, 3)
    good.kinds[new] = "sigmoid"
    good.links[book.link(0, new)] = [0, new, 1.0, True]
    for parents in ((good, bad), (bad, good)):
        child = growing.crossed(rng, *parents)
        assert child.links.keys() == good.links.keys() and child.kinds == good.kinds
        for k in bad.links:
            assert child.links[k][2] in (good.links[k][2], bad.links[k][2])


def test_links_only_go_forward():
    s = settings("growing", new_node=0.3, new_link=0.5)
    rng, book = np.random.default_rng(4), Book(3)
    one = Genome.small(book, rng)
    for _ in range(200):
        one.changed(rng, s, ("sigmoid",))
        assert all(book.place[a] < book.place[b] for a, b, _weight, _on in one.links.values())
    assert one.hidden() > 5 and np.isfinite(one.answer(np.ones((2, 3)))).all()


def test_neat_solves_the_four_corners_about_as_fast_as_published():
    """The paper needs 4755 networks on average with a group of 150, and every run succeeds."""
    s, found = settings("growing", data="four", members=150, looks=20_000), []
    for seed in range(8):
        task = Task(s, 1, np.random.default_rng(seed))
        for _round in growing.neat(task, s):
            if task.over:
                break
        found.append(task.found or np.inf)
    assert np.isfinite(found).sum() >= 7
    assert 4755 / 2 < np.median(found) < 4755 * 2


@pytest.mark.parametrize("kind", ["tanh", "relu", "sine"])
def test_the_slope_is_that_of_small_steps(kind):
    rng, shape = np.random.default_rng(5), Shape([4, 3], kind)
    at = np.column_stack([rng.normal(size=(9, 2)), np.ones(9)])
    wanted, row = (rng.random(9) < 0.5).astype(float), shape.start(rng)

    def loss(row):
        out = shape.answer(row, at)
        return -np.mean(wanted * np.log(out) + (1 - wanted) * np.log(1 - out))

    steps = 1e-6 * np.eye(shape.many)
    small = [(loss(row + step) - loss(row - step)) / 2e-6 for step in steps]
    assert shape.slope(row, at, wanted) == pytest.approx(small, abs=1e-7)


def test_the_oldest_dies_and_not_the_worst():
    s = settings("aging", data="spiral", alive=6)
    task = Task(s, 1, np.random.default_rng(6))
    rounds = [one.scores for one in islice(growing.aging(task, s), 12)]
    for before, after in zip(rounds, rounds[1:], strict=False):
        assert after[:-1] == before[1:]
    # Now and then that is the best one.
    assert any(before[0] == max(before) for before in rounds)


def test_every_link_is_painted_after_where_it_is():
    book = Book(5)
    one = Genome.small(book, np.random.default_rng(7), "line")
    # The weight is the place of the node in the row.
    for k, weight in enumerate([0, 0, 1, 0, 0]):
        one.links[k][2] = weight
    weights = growing.painted(one)
    row = np.linspace(-1, 1, growing.WIDE)
    wanted = np.where(np.abs(row) < 0.2, 0, np.sign(row) * (np.abs(row) - 0.2) / 0.8 * 5)
    assert weights[:3] == pytest.approx(np.tile(wanted, (3, 1)))
    assert weights[3] == pytest.approx(0)


ENDS = [
    ("weights", "ring", 5),
    ("cloud", "moons", 5),
    ("slope", "ring", 5),
    ("slope", "spiral", 0),
    ("chance", "ring", 0),
    ("growing", "ring", 0),
]


@pytest.mark.parametrize(("method", "data", "found"), ENDS)
def test_the_examples_say_how_many_seeds_get_it_right(method, data, found):
    assert growing.ends(method, settings(method, data=data))[0] == found


def test_shapes_that_breed_find_one_for_the_spirals():
    there, _looks, right = growing.ends("aging", settings("aging", data="spiral"))
    assert there >= 1 and right > 0.95
