"""The lab "Formulas that breed": what is written is what is calculated, and the published ways to
read a row, a net and a list."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from labs import formula
from labs.formula import DATA, SIGNS, Net, Program, Search, ends_, unfolded, value, write
from labs.lab import Choice

LAB = formula.FORMULA
X = np.linspace(-1, 1, 21)


def settings(method, **other):
    dials = (*LAB.settings, *LAB.methods[method].settings)
    usual = {
        one.name: next(iter(one.options)) if isinstance(one, Choice) else one.value for one in dials
    }
    return SimpleNamespace(**({"added": []} | usual | other))


class Shy(float):
    """A number whose division by nothing is one, as in the lab."""

    def _new(self, other, way):
        return Shy(getattr(float(self), way)(float(other)))

    def __add__(self, other):
        return self._new(other, "__add__")

    def __sub__(self, other):
        return self._new(other, "__sub__")

    def __mul__(self, other):
        return self._new(other, "__mul__")

    def __truediv__(self, other):
        return Shy(1) if abs(other) < 1e-3 else self._new(other, "__truediv__")


def by_text(text, x):
    """The text of a formula, calculated by Python itself."""
    text = text.replace("×", "*").replace("−", "-").replace("sin", "sine")
    text = text.replace("1", "one").replace("2", "two")
    names = {"x": Shy(x), "one": Shy(1), "two": Shy(2), "sine": lambda a: Shy(math.sin(a))}
    return eval(text, {"__builtins__": {}}, names)  # noqa: S307 - our own text


@pytest.mark.parametrize("kind", ["trees", "wires", "lists", "rows", "grammar"])
def test_the_text_of_a_formula_is_what_is_calculated(kind):
    rng, given, done = np.random.default_rng(5), ends_(X), 0
    while done < 60:
        if kind == "trees":
            tree = formula.grown(rng, 5)
            ours, text = value(tree, given), write(tree, True)
        elif kind == "wires":
            net = Net.any_(rng, 12)
            ours, text = net.value(given), net.write(most=10**6)
        elif kind == "lists":
            steps = Program.any_(rng, 8)
            ours, text = steps.value(given), steps.write(most=10**6)
        elif kind == "rows":
            row = [int(rng.integers(8)) for _ in range(10)] + [
                int(rng.integers(5, 8)) for _ in range(11)
            ]
            tree, _used = unfolded(row)
            ours, text = value(tree, given), write(tree, True)
        else:
            tree, _used = formula.spoken(rng.integers(256, size=40))
            if tree is None:
                continue
            ours, text = value(tree, given), write(tree, True)
        with np.errstate(all="ignore"):
            theirs = [by_text(text, x) for x in X]
        assert np.broadcast_to(ours, X.shape) == pytest.approx(theirs, rel=1e-9, abs=1e-9), text
        done += 1


def test_a_row_is_read_level_by_level():
    """The example of Ferreira 2001, Q*-+abcd, is the root of (a - b)·(c + d). Here with a sine."""
    row = [SIGNS.index(sign) for sign in "s*-+x12x"]
    assert unfolded(row) == (("sin", ("*", ("-", ("x",), ("1",)), ("+", ("2",), ("x",)))), 8)


def test_every_row_is_a_formula():
    """A tail of one more than the head is always long enough, as published."""
    rng = np.random.default_rng(6)
    for _ in range(500):
        row = [*rng.integers(5, size=formula.HEAD), *rng.integers(5, 8, size=formula.HEAD + 1)]
        _tree, used = unfolded(row)
        assert used <= len(row)


def test_numbers_choose_the_rules():
    # 5 % 5 = 0: two formulas. 3 and 0: x. 2: times. 7 % 5 = 2: a sine of 4, 3: the number 2.
    assert formula.spoken([5, 3, 0, 2, 7, 4, 3]) == (("*", ("x",), ("sin", ("2",))), 7)
    # Only ever two more formulas: it never ends.
    assert formula.spoken([0])[0] is None


def test_what_is_not_used_does_not_count():
    rng, given = np.random.default_rng(7), ends_(X)
    for _ in range(40):
        net = Net.any_(rng, 20)
        other = net.changed(rng, 0)
        for k in range(20):
            if net.FIRST + k not in net.used():
                other.kinds[k], other.inputs[k] = 0, 0
        assert np.array_equal(net.value(given), other.value(given), equal_nan=True)
        steps = Program.any_(rng, 15)
        short = Program(np.reshape(steps.used(), (-1, 4)).astype(int))
        assert np.array_equal(steps.value(given), short.value(given), equal_nan=True)


def test_a_branch_changes_its_place():
    tree = ("+", ("sin", ("x",)), ("*", ("1",), ("2",)))
    new = formula.swapped(tree, (2, 1), ("sin", ("2",)))
    assert new == ("+", ("sin", ("x",)), ("*", ("sin", ("2",)), ("2",)))
    assert formula.part_at(new, (2, 1)) == ("sin", ("2",))
    assert (formula.size(new), formula.depth(new)) == (7, 4)


def test_the_last_digits_of_a_sine_do_not_change_the_order():
    """They differ from one computer to the next. The search has to be the same on all of them."""
    search = Search(X, DATA["waves"][1](X), np.random.default_rng(0), 100)
    here = value(("sin", ("x",)), search.given)
    assert search.far(here) == search.far(here * (1 + 2e-16)) == search.far(here * (1 - 2e-16))


def test_a_formula_is_found_when_every_point_is_hit():
    y = DATA["three"][1](X)
    search = Search(X, y, np.random.default_rng(0), 100)
    right = ("+", ("*", ("*", ("x",), ("x",)), ("+", ("x",), ("1",))), ("x",))
    assert search.far(value(("x",), search.given)) > 0 and search.found is None
    assert search.far(value(right, search.given)) == pytest.approx(0, abs=1e-12)
    assert search.found == 2


ENDS = [
    ("trees", "waves", 1),
    ("rows", "four", 7),
    ("grammar", "four", 0),
    ("chance", "four", 0),
    ("trees", "corner", 0),
]


@pytest.mark.parametrize(("method", "data", "found"), ENDS)
def test_the_examples_say_how_many_seeds_hit_it(method, data, found):
    assert formula.ends(method, settings(method, data=data))[0] == found
