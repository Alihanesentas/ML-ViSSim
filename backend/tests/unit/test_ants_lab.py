"""The lab "Ants find the way": the shortest way, and the published rules for the scent."""

from itertools import permutations
from types import SimpleNamespace

import numpy as np
import pytest

from labs import ants
from labs.lab import Choice

LAB = ants.ANTS


def settings(method, **other):
    dials = (*LAB.settings, *LAB.methods[method].settings)
    usual = {
        one.name: next(iter(one.options)) if isinstance(one, Choice) else one.value for one in dials
    }
    return SimpleNamespace(**({"added": []} | usual | other))


def too_long(method, **other):
    return float(list(LAB.methods[method].run(settings(method, **other)))[-1].scores[0][0][:-2])


def exact(table):
    """The shortest tour, from all sets of cities (Held and Karp 1962)."""
    n = len(table)
    ends = {(1 << k, k): table[0, k + 1] for k in range(n - 1)}
    for some in range(1, 1 << (n - 1)):
        for k in range(n - 1):
            if some >> k & 1 and some != 1 << k:
                rest = some ^ (1 << k)
                ends[some, k] = min(
                    ends[rest, j] + table[j + 1, k + 1] for j in range(n - 1) if rest >> j & 1
                )
    return min(ends[(1 << (n - 1)) - 1, k] + table[k + 1, 0] for k in range(n - 1))


@pytest.mark.parametrize("kind", ["random", "towns", "ring"])
def test_the_shortest_way_is_the_shortest(kind):
    for seed in range(4):
        cities = ants.places(kind, 11, seed, [])
        found, tour = ants.shortest(tuple(map(tuple, cities)))
        assert found == pytest.approx(exact(ants.distances(cities)))
        assert sorted(tour) == list(range(11))


def test_the_shortest_way_through_berlin_is_the_published_one():
    """TSPLIB gives 7542 for berlin52, with every distance rounded to a whole number."""
    cities = ants.places("berlin", 0, 0, [])
    _found, tour = ants.shortest(tuple(map(tuple, cities)))
    assert len(ants.BERLIN) == 52
    assert ants.length(np.rint(ants.distances(ants.BERLIN)), tour) == 7542


def test_untying_leaves_no_turn_that_helps():
    table = ants.distances(ants.places("random", 12, 5, []))
    tour = ants.untied(table, np.arange(12))
    now = ants.length(table, tour)
    for i in range(12):
        for j in range(i + 1, 12):
            turned = np.concatenate([tour[:i], tour[i : j + 1][::-1], tour[j + 1 :]])
            assert ants.length(table, turned) > now - 1e-9


def colony(kind, method, count=7):
    table = ants.distances(ants.places("random", count, 2, []))
    return ants.Colony(table, np.random.default_rng(4), settings(method, ants=5), kind)


def test_ants_choose_as_often_as_the_formula_says():
    """The first step of the ant system: the chance is scent times closeness to the fifth."""
    one = colony("system", "system")
    one.s.ants = 7000
    one.scent = one.scent * np.random.default_rng(1).uniform(0.5, 2, one.scent.shape)
    tours = one.walk()
    start = tours[tours[:, 0] == 3]
    wish = one.scent[3] * np.where(np.arange(7) == 3, 0, one.table[3] ** 0.0)
    wish[np.arange(7) != 3] /= one.table[3][np.arange(7) != 3] ** 5
    seen = np.bincount(start[:, 1], minlength=7) / len(start)
    assert seen == pytest.approx(wish / wish.sum(), abs=0.04)
    assert (np.sort(tours, axis=1) == np.arange(7)).all()


def edges(tour):
    return [frozenset(pair) for pair in zip(tour, np.roll(tour, -1), strict=True)]


def test_the_scent_changes_as_published():
    # Ant system: all of it fades, and every ant leaves 1 / length, the elite ones as well.
    one = colony("system", "system")
    before, tours = one.scent.copy(), one.walk()
    talls = one.learn(tours)
    a, b = 1, 4
    wanted = 0.5 * before[a, b] + sum(
        1 / tall
        for tour, tall in zip(tours, talls, strict=True)
        if frozenset((a, b)) in edges(tour)
    )
    if frozenset((a, b)) in edges(one.best):
        wanted += 8 / one.tall
    assert one.scent[a, b] == pytest.approx(wanted) == one.scent[b, a]
    # Ant colony system: only the best tour.
    one = colony("colony", "colony")
    tours = one.walk()
    before = one.scent.copy()
    one.learn(tours)
    for a, b in permutations(range(7), 2):
        wanted = before[a, b]
        if frozenset((a, b)) in edges(one.best):
            wanted = 0.9 * wanted + 0.1 / one.tall
        assert one.scent[a, b] == pytest.approx(wanted)
    # Max-min ant system: two limits, so that the best tour is built with a chance of 5 %.
    one = colony("limits", "limits")
    for _ in range(100):
        one.learn(one.walk())
    most, least = 1 / (0.1 * one.tall), one.scent[one.scent > 0].min()
    assert 0.9 * most < one.scent.max() <= most
    # On average half of the cities are still open, and each step takes the best one.
    right = most / (most + (7 / 2 - 1) * least)
    assert right**7 == pytest.approx(0.05)


def test_the_order_crossover_is_that_of_the_books():
    """Every city once, a piece of one parent in its place, the rest in the order of the other."""
    rng = np.random.default_rng(0)
    for _ in range(50):
        one, other = rng.permutation(9), rng.permutation(9)
        child, a, b = ants.ordered(rng, one, other)
        assert sorted(child) == list(range(9)) and (child[a:b] == one[a:b]).all()
        rest = [city for city in child if city not in one[a:b]]
        assert rest == [city for city in other if city not in one[a:b]]


ENDS = [
    ("system", {}, 0.4, 2),
    ("system", {"near": 2, "elite": 30, "fade": 0.9}, 4, 3),
    ("system", {"near": 0}, 67, 15),
    ("genetic", {}, 14, 8),
    ("untying", {}, 1.9, 1.5),
]


@pytest.mark.parametrize(("method", "other", "wanted", "apart"), ENDS)
def test_the_examples_say_how_long_the_tours_are(method, other, wanted, apart):
    found = [too_long(method, seed=seed, **other) for seed in range(1, 9)]
    assert np.median(found) == pytest.approx(wanted, abs=apart)


def test_children_that_untie_themselves_find_the_way():
    assert sum(too_long("memetic", map="berlin", seed=seed) == 0 for seed in range(1, 7)) >= 5


def test_a_click_adds_a_city():
    plan = ants.Map(settings("untying", added=[[0.5, 0.5]]))
    assert plan.n == 31 and (plan.cities[-1] == 0.5).all()
