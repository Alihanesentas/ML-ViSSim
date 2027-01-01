"""The lab "Generation by generation": the published rules, and what its examples say."""

import math
from itertools import islice
from types import SimpleNamespace

import numpy as np
import pytest

from labs import offspring
from labs.grounds import GROUNDS, Ground, Search
from labs.lab import Choice

LAB = offspring.OFFSPRING


def settings(method, **other):
    dials = (*LAB.settings, *LAB.methods[method].settings)
    usual = {
        one.name: next(iter(one.options)) if isinstance(one, Choice) else one.value for one in dials
    }
    return SimpleNamespace(**(usual | other))


def births(method, seed=0, **other):
    s = settings(method, **other)
    search = Search(Ground(s.ground, s.pairs), np.random.default_rng(seed), s.tries)
    return search, offspring.WAYS[method](search, s)


@pytest.mark.parametrize("name", GROUNDS)
def test_the_lowest_places_are_the_lowest(name):
    ground = Ground(name)
    assert ground.heights(ground.lowest) == pytest.approx(0, abs=1e-3)
    line = np.linspace(-2, 2, 401)
    everywhere = np.stack(np.meshgrid(line, line), axis=-1)
    assert ground.heights(everywhere).min() > -1e-9
    # Several pairs: the average of what each of them has.
    two = np.array([[0.3, -1.1, 1.4, 0.2]])
    apart = ground.heights(two.reshape(2, 2)).mean()
    assert Ground(name, 2).heights(two)[0] == pytest.approx(apart)


def test_children_of_the_binary_crossover_are_spread_as_published():
    """Deb and Agrawal 1995: the middle of both children is that of the parents. The spread
    factor is below b < 1 with the chance b³ / 2."""
    rng = np.random.default_rng(3)
    one, other = np.full((40_000, 1), -1.0), np.full((40_000, 1), 1.0)
    children = offspring.cross(rng, one, other, "sbx")[:, 0]
    wide = np.abs(children)
    assert children.mean() == pytest.approx(0, abs=0.03)
    for b in (0.5, 0.8, 1.0):
        assert (wide < b).mean() == pytest.approx(b**3 / 2, abs=0.01)
    assert (wide < 2).mean() == pytest.approx(1 - 2**-3 / 2, abs=0.01)


def test_one_fifth_of_the_children_are_better():
    """The rule of Rechenberg holds the share of successes near a fifth."""
    search, course = births("single", ground="ditch", tries=3000)
    won = [brood.after is brood.born for brood in islice(course, 600)]
    assert 0.12 < np.mean(won[100:]) < 0.3


def test_differential_evolution_adds_a_difference_and_never_climbs():
    search, course = births("differential", mix=1, force=0.5)
    brood = next(course)
    group, ground = brood.group, search.ground
    for made in brood.crossed[np.abs(brood.crossed).max(axis=1) < 2]:
        fits = group[:, None, None] + 0.5 * (group[None, :, None] - group[None, None])
        assert np.abs(fits - made).sum(axis=-1).min() < 1e-12
    assert (ground.heights(brood.after) <= ground.heights(brood.group)).all()


def test_differential_evolution_gets_as_low_as_that_of_scipy():
    optimize = pytest.importorskip("scipy.optimize")
    ground, ours, theirs = Ground("valley"), [], []
    for seed in range(20):
        search, course = births("differential", seed=seed, ground="valley", tries=800)
        next(brood for brood in course if search.over)
        ours.append(np.log10(search.best))
        found = optimize.differential_evolution(
            ground.heights, [(-2, 2)] * 2, strategy="rand1bin", mutation=0.7, recombination=0.9,
            popsize=10, maxiter=39, tol=0, polish=False, init="random", updating="deferred",
            rng=seed,
        )  # fmt: skip
        theirs.append(np.log10(found.fun))
    assert np.median(ours) == pytest.approx(np.median(theirs), abs=1.0)


def test_jade_remembers_what_worked():
    """Zhang and Sanderson 2009: the means move by a tenth towards the successful ones."""
    _search, course = births("jade", ground="ditch", tries=3000)
    facts = [brood.facts for brood in islice(course, 60)]
    force = [float(one["Learned scale factor F"]) for one in facts]
    assert force[0] == 0.5 and np.abs(np.diff(force)).max() <= 0.06
    assert len(set(force)) > 5


@pytest.mark.parametrize("method", ["shade", "lshade"])
def test_the_memory_keeps_what_brought_most(method, monkeypatch):
    """Tanabe and Fukunaga 2013 and 2014: averages weighted with what was gained. The forces of
    the first generation are read off from what they made."""
    seen = []
    ours = offspring._to_the_best

    def spy(rng, group, heights, old, forces, mixes, share, told):
        seen.append((forces, mixes))
        return ours(rng, group, heights, old, forces, mixes, share, told)

    monkeypatch.setattr(offspring, "_to_the_best", spy)
    search, course = births(method, ground="bowls", tries=1000, members=40, memory=3)
    first, second, *rest = [next(course), next(course), *course_until_over(search, course)]
    gain = search.ground.heights(first.group) - search.ground.heights(first.born)
    won, (forces, mixes) = np.maximum(gain, 0), seen[0]
    assert first.facts["Remembered scale factors"] == "0.50 0.50 0.50"
    wanted = (won * forces**2).sum() / (won * forces).sum()
    assert second.facts["Remembered scale factors"] == f"{wanted:.2f} 0.50 0.50"
    assert (mixes >= 0).all() and (mixes <= 1).all() and (forces > 0).all() and forces.max() <= 1
    sizes = [len(first.after), len(second.after), *(len(brood.after) for brood in rest)]
    if method == "shade":
        assert set(sizes) == {40}
    else:
        # From 40 to 4 in a straight line: after 80 of 1000 tries 3 are gone.
        assert sizes[0] == 37 and sizes[-1] == 4 and sizes == sorted(sizes, reverse=True)


def course_until_over(search, course):
    while not search.over:
        yield next(course)


def test_the_cloud_of_natural_evolution_moves_as_the_paper_says():
    """One step by hand, with the exponential of a matrix as a sum."""
    search, course = births("natural", ground="valley", throws=10, width=0.5)
    first, second = next(course), next(course)
    here, count = first.group[0], 10
    drawn = (first.born - here) / 0.5
    ranks = np.argsort(np.argsort(search.ground.heights(first.born)))
    worth = np.maximum(0, math.log(count / 2 + 1) - np.log(ranks + 1))
    worth = worth / worth.sum() - 1 / count
    assert second.group[0] == pytest.approx(here + 0.5 * worth @ drawn)
    pull = sum(u * (np.outer(z, z) - np.eye(2)) for u, z in zip(worth, drawn, strict=True))
    # With one rate for size and shape, the spread is multiplied by exp(rate · pull).
    rate = (9 + 3 * math.log(2)) / (5 * 2 * math.sqrt(2))
    power, grown = np.eye(2), np.eye(2)
    for k in range(1, 30):
        power = power @ (rate * pull) / k
        grown = grown + power
    wide = float(second.facts["Standard deviation of the distribution"])
    assert wide == pytest.approx(math.sqrt(0.25 * np.trace(grown) / 2), rel=5e-3)


def test_the_best_clones_change_least():
    search, course = births("clones", ground="four", fresh=0)
    brood = next(course)
    away = np.linalg.norm(brood.born - brood.parents[:, 0], axis=1).reshape(12, 5).mean(axis=1)
    order = np.argsort(search.ground.heights(brood.group))
    assert away[order[0]] < 0.1 < away[order[-1]]
    assert (search.ground.heights(brood.after) <= search.ground.heights(brood.group)).all()


def test_neighbours_share_what_a_place_is_worth():
    """Goldberg and Richardson 1987: with it a group spreads over the valleys, without it not."""

    def valleys(method):
        return offspring.ends(method, settings(method, ground="four", tries=1200, seed=1))[2]

    assert valleys("sharing") > 2.5 > 1.5 > valleys("genetic")
    assert valleys("clones") > 3


ENDS = [
    ("matrix", {"ground": "valley", "seed": 2}, 16),
    ("entropy", {"ground": "valley", "seed": 2}, 1),
    ("differential", {"ground": "bowls"}, 10),
    ("jade", {"ground": "bowls"}, 20),
    ("lshade", {"ground": "bowls"}, 20),
    ("genetic", {"ground": "trap"}, 2),
    ("chance", {"ground": "trap"}, 7),
    ("matrix", {"ground": "ditch", "pairs": 4, "tries": 2000}, 20),
    ("genetic", {"ground": "ditch", "pairs": 4, "tries": 2000}, 0),
    ("chance", {"ground": "ditch", "pairs": 4, "tries": 2000}, 0),
]


@pytest.mark.parametrize(("method", "other", "there"), ENDS)
def test_the_examples_say_how_often_it_arrives(method, other, there):
    # Another computer may round differently, and one seed may then end elsewhere.
    assert abs(offspring.ends(method, settings(method, **other))[0] - there) <= 1
