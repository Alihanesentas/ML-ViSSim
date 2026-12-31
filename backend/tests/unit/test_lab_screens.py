"""Stepping into a training, and the groups that one screen gives to the others."""

import numpy as np
import pytest

from algorithms import ALGORITHMS
from services.playground import own_data, views
from services.playground.own_model import Formulas, OwnModel
from services.playground.walks import Turn, walk

NAMES = ["LBFGS", "BFGS", "Adam", "GradientDescent", "Momentum"]


def task():
    seen, new = own_data.make("sin(2 x1) + x2", 2, 100, 0.1, 0, 3, 0)
    formulas = Formulas("v * tanh(a*x1 + b*x2) + c", "(p - y)^2 / 2", tuple(seen.columns))
    return OwnModel(formulas, formulas.weights, {}), seen, new, np.array([0.6, -0.4, 0.9, 0.2])


def run(name, steps=30, turn=None, start=None):
    model, seen, new, usual = task()
    start = usual if start is None else start
    return walk(model, seen, new, ALGORITHMS.get(name)({}), start, steps, turn=turn)["path"]


@pytest.mark.parametrize("name", NAMES)
def test_nothing_changes_before_the_step(name):
    plain = run(name)
    same = run(name, turn=Turn(12, {}, ALGORITHMS.get(name)({}), 0))
    assert (plain == same).all()
    other = run(name, turn=Turn(12, {1: 2.0}, ALGORITHMS.get(name)({}), 0))
    assert (plain[:12] == other[:12]).all()
    assert other[12][1] == 2.0 and (other[12][[0, 2, 3]] == plain[12][[0, 2, 3]]).all()
    assert np.abs(other[13] - plain[13]).max() > 1e-6


def test_another_algorithm_goes_on_from_there_as_from_a_start():
    turned = run("Adam", turn=Turn(10, {}, ALGORITHMS.get("GradientDescent")({}), 0))
    fresh = run("GradientDescent", steps=20, start=run("Adam")[10])
    assert turned[10:] == pytest.approx(fresh, abs=1e-12)


def test_the_groups_are_those_of_scikit_learn():
    from sklearn.cluster import KMeans

    from services.clusters import cluster_steps

    seen, _new = own_data.make("x1", 5, 300, 0.1, 0, 3, 0)
    x = views.even(seen.columns)
    told = views.groups(seen, 4)
    begin = cluster_steps.first_centres(x, 4, "spread", 0)
    theirs = KMeans(4, init=begin, n_init=1, tol=0, algorithm="lloyd").fit(x)
    assert told["labels"][-1] == theirs.labels_.tolist()
    # The last centres are the means of their rows, so nothing moves any more.
    assert np.array(told["centres"][-1]) == pytest.approx(theirs.cluster_centers_)
    assert told["squares"][-1] == pytest.approx(theirs.inertia_)
    assert told["sizes"][-1] == np.bincount(theirs.labels_).tolist()
    assert (np.diff(told["squares"]) <= 1e-9).all()


def test_groups_become_columns_that_know_nothing_of_the_new_rows():
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    from services.clusters import cluster_steps

    seen, new = own_data.make("x1", 4, 200, 0.1, 0, 3, 0)
    more, fresh = views.with_groups(seen, new, 3)
    assert list(more.columns)[-2:] == ["g2", "g3"] == list(fresh.columns)[-2:]
    x, z = (np.column_stack(list(one.columns.values())) for one in (seen, new))
    scale = StandardScaler().fit(x)
    begin = cluster_steps.first_centres(scale.transform(x), 3, "spread", 0)
    theirs = KMeans(3, init=begin, n_init=1, tol=0, algorithm="lloyd").fit(scale.transform(x))
    for rows, told in ((x, more), (z, fresh)):
        labels = theirs.predict(scale.transform(rows))
        for k in (1, 2):
            assert (told.columns[f"g{k + 1}"] == (labels == k)).all()
