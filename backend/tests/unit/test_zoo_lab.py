"""The lab "New names, old ideas": who is drawn to the middle, compared with a published list,
and the rules where they can be worked out."""

from types import SimpleNamespace

import numpy as np
import pytest

from labs import zoo
from labs.grounds import GROUNDS, Ground, Search
from labs.lab import Choice

LAB = zoo.ZOO
USUAL = {
    one.name: next(iter(one.options)) if isinstance(one, Choice) else one.value
    for one in (*LAB.settings, zoo.MEMBERS)
}


def herd(name="bowls", pairs=2, seed=0, tries=1500, count=20):
    ground = Ground(name, pairs, np.array([0.9, -1.1]) - GROUNDS[name][2][0])
    return zoo.Herd(Search(ground, np.random.default_rng(seed), tries), count)


def at(w, share):
    """As if so much of the tries were used up."""
    w.search.tries = round(share * w.search.most)
    return w


# Kudela 2023, "The evolutionary computation methods no one should use": found to be drawn to
# the middle ...
DRAWN = (
    "wolves", "whales", "waves", "hawks", "arithmetic", "slime", "balance", "predators", "sparrows",
    "butterflies", "lessons", "elephants",
)  # fmt: skip
# ... and not.
FREE = (
    "fireflies", "bats", "moths", "grasshoppers", "harmony", "cuckoos", "antlions", "lands",
    "pollen", "weeds", "cats", "universes", "storm",
)  # fmt: skip


@pytest.mark.parametrize("name", [*DRAWN, *FREE])
def test_the_same_ones_are_drawn_to_the_middle_as_published(name):
    """His limit is the same: more than ten times as good with the goal in the middle."""
    s = SimpleNamespace(**(USUAL | {"ground": "ditch", "pairs": 3, "tries": 3000}))
    better = zoo.ends(name, s, "aside")[1] / zoo.ends(name, s, "middle")[1]
    assert (better > 10) == (name in DRAWN), better


@pytest.mark.parametrize("name", zoo.RULES)
def test_every_rule_counts_its_tries_and_stays_on_the_ground(name, monkeypatch):
    w, asked = herd("valley"), []
    ours = w.search.ground.heights
    monkeypatch.setattr(w.search.ground, "heights", lambda p: asked.append(len(p)) or ours(p))
    first, before = w.search.tries, w.search.best
    for _ in range(30):
        zoo.RULES[name][0](w)
        assert w.here.shape == (20, 4) and np.abs(w.here).max() <= 2
        assert w.heights == pytest.approx(ours(w.here))
    assert w.search.tries - first == sum(asked) > 0
    assert w.search.best <= before


@pytest.mark.parametrize(
    "name", ["cuckoos", "lessons", "jaya", "pollen", "balance", "predators", "butterflies", "storm"]
)
def test_these_only_ever_move_to_a_lower_place(name):
    w = herd()
    for _ in range(20):
        # Jaya and the others keep everybody's place in the list.
        before = w.heights.copy()
        zoo.RULES[name][0](w)
        assert (w.heights <= before).all()


@pytest.mark.parametrize("name", ["antlions", "weeds", "harmony"])
def test_these_keep_the_best_of_old_and_young(name):
    w = herd()
    for _ in range(20):
        before = np.sort(w.heights)
        zoo.RULES[name][0](w)
        assert (np.sort(w.heights) <= before).all()


def test_the_wolves_end_in_the_middle_of_their_leaders():
    """In the last round the published a is zero, and nothing is left of the jumps."""
    w = at(herd(), 1)
    leaders = w.here[np.argsort(w.heights)[:3]]
    zoo.wolves(w)
    assert w.here == pytest.approx(np.broadcast_to(leaders.mean(axis=0), w.here.shape))


def test_the_moths_have_one_flame_in_the_end():
    w = at(herd(), 1)
    flame, before = w.best.copy(), w.here.copy()
    zoo.moths(w)
    # |flame - moth| · e^t · cos 2πt + flame, with t from -2 to 1.
    far = np.abs(w.here - flame)
    assert (far <= np.abs(flame - before) * np.e + 1e-9).all()


def test_what_the_masses_pull_does_not_depend_on_the_distance():
    """Gauci, Dodd and Groß 2012: "GSA" is not based on the law of gravity."""

    def pulled(far):
        w = herd(pairs=1, count=10)
        w.here = np.zeros((10, 2))
        w.here[0] = far, 0
        w.heights = np.ones(10)
        w.heights[0] = 0
        zoo.masses(w)
        return w.memo["speed"][1:, 0]

    assert pulled(0.5) == pytest.approx(pulled(1.5))
    assert (pulled(1.0) >= 0).all() and pulled(1.0).max() > 1


def test_flights_are_as_long_as_those_of_levy():
    """The chance of a step longer than x falls as x to the power of -1.5."""
    long = np.abs(zoo.flight(np.random.default_rng(1), 400_000))
    assert (long > 20).mean() / (long > 10).mean() == pytest.approx(2**-1.5, abs=0.03)


def test_arithmetic_is_multiplied_by_nearly_nothing():
    """(upper - lower) · μ + lower with the published μ = 0.499, with sides that are equal."""
    w = herd()
    zoo.arithmetic(w)
    assert np.abs(w.here).max() < 0.1 or np.abs(w.here - w.best).min() < 0.01
    assert zoo.WIDE * 0.499 - zoo.EDGE == pytest.approx(-0.004)


ENDS = [
    ("whales", 13, 0),
    ("arithmetic", 20, 0),
    ("harmony", 16, 20),
    ("wolves", 4, 1),
    ("fireworks", 14, 0),
]


@pytest.mark.parametrize(("name", "middle", "aside"), ENDS)
def test_the_examples_say_how_often_they_arrive(name, middle, aside):
    s = SimpleNamespace(**USUAL)
    for seed, goal in ((s.seed, "middle"), (s.seed, "aside")):
        s.seed = seed
        wanted = middle if goal == "middle" else aside
        # Another computer may round differently, and some seeds may then end elsewhere.
        assert abs(zoo.ends(name, s, goal)[0] - wanted) <= 1


def test_some_end_no_better_than_pure_chance():
    s = SimpleNamespace(**USUAL)
    chance = zoo.ends("chance", s, "aside")[1]
    for name in ("arithmetic", "masses", "sparrows", "butterflies"):
        assert zoo.ends(name, s, "aside")[1] > chance


def test_the_lowest_one_becomes_the_black_hole_before_anyone_is_eaten():
    """Hatamlou 2013: who falls to a lower place than the hole trades places with it first."""
    w = herd()
    # All come half way to the hole at 1: one falls to -1, which is lowest, all others close to 1.
    w.here = np.zeros((w.count, w.size))
    w.here[:, 0] = [1, -3] + [1.1] * (w.count - 2)
    w.heights = np.array([1.5] + [2.0] * (w.count - 1))
    w.random = lambda: np.full(w.here.shape, 0.5)
    w.search.ask = lambda places: np.where(places[:, 0] < 0, 0.0, 1.5)
    zoo.hole(w)
    # The new hole is as low as it gets, so it has no size, and those near the old one live on.
    assert np.allclose(w.here[:, 0], [1, -1] + [1.05] * (w.count - 2))
