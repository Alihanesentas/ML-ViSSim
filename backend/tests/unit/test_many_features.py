"""The pictures of models with many weights and of rows with many columns."""

import numpy as np
import pytest

from algorithms import ALGORITHMS
from core.errors import InvalidInput
from services.playground import own_data, views
from services.playground.own_data import Rows
from services.playground.own_model import Formulas, OwnModel
from services.playground.walks import walk

NET = "v1 * tanh(a1*x1 + b1*x2 + c1*x3) + v2 * tanh(a2*x1 + b2*x2 + c2*x3) + d"


@pytest.fixture(scope="module")
def trained():
    seen, new = own_data.make("sin(2 x1) + x2 x3", 3, 120, 0.1, 0, 3, 0)
    formulas = Formulas(NET, "(p - y)^2 / 2", tuple(seen.columns))
    model = OwnModel(formulas, formulas.weights, {})
    start = np.random.default_rng(1).normal(size=len(model.learned))
    paths = [
        walk(model, seen, new, ALGORITHMS.get(name)({}), start, 60)["path"]
        for name in ("LBFGS", "Adam")
    ]
    return model, seen, paths


def test_the_plane_shows_the_cost_of_the_weights_it_stands_for(trained):
    model, seen, (path, _other) = trained
    found = views.along_the_way(model, seen, [path], path[-1])
    ways = np.array(found["directions"])
    assert ways @ ways.T == pytest.approx(np.eye(2), abs=1e-12)
    for i, j in [(0, 0), (7, 31), (22, 22), (44, 3)]:
        there = path[-1] + found["w0"][j] * ways[0] + found["w1"][i] * ways[1]
        assert found["cost"][i][j] == pytest.approx(model.calculate_cost(seen, there), rel=1e-12)


def test_the_end_lies_on_the_drawn_surface_at_the_cost_of_the_last_step(trained):
    model, seen, _paths = trained
    start = np.random.default_rng(1).normal(size=len(model.learned))
    for name, steps in (("LBFGS", 60), ("Adam", 25)):
        run = walk(model, seen, seen, ALGORITHMS.get(name)({}), start, steps)
        found = views.along_the_way(model, seen, [run["path"]], run["path"][-1])
        i, j = (int(np.abs(found[axis]).argmin()) for axis in ("w1", "w0"))
        assert abs(found["w0"][j]) < 1e-9 and abs(found["w1"][i]) < 1e-9
        assert found["cost"][i][j] == pytest.approx(run["cost"][-1], rel=1e-12)
        # The grid is still even and holds the whole way.
        for axis in ("w0", "w1"):
            way = found["ways"][0][axis]
            assert found[axis][0] < min(way) and max(way) < found[axis][-1]
            assert np.diff(found[axis]) == pytest.approx(np.diff(found[axis])[0])


def test_the_plane_is_the_one_that_holds_most_of_the_way(trained):
    from sklearn.decomposition import TruncatedSVD

    model, seen, paths = trained
    path, end = paths[0], paths[0][-1]
    found = views.along_the_way(model, seen, [path], end)
    theirs = TruncatedSVD(2, algorithm="arpack").fit(path - end)
    held = ((path - end) @ theirs.components_.T) ** 2
    assert found["held"][0] == pytest.approx(held.sum() / ((path - end) ** 2).sum())
    # The way ends in the middle, and its places are the shadow of the weights.
    assert found["ways"][0]["w0"][-1] == found["ways"][0]["w1"][-1] == 0
    shadow = (path - end) @ np.array(found["directions"]).T
    assert np.column_stack(list(found["ways"][0].values())) == pytest.approx(shadow)
    # Two ways share a plane, and neither is held worse than by chance.
    both = views.along_the_way(model, seen, paths, end)
    assert len(both["ways"]) == 2 and min(both["held"]) > 2 / len(end)


def test_a_way_of_one_step_has_a_plane_and_no_way_has_none(trained):
    model, seen, (path, _other) = trained
    found = views.along_the_way(model, seen, [path[:2]], path[1])
    assert found["held"][0] == pytest.approx(1) and len(found["directions"]) == 2
    with pytest.raises(InvalidInput):
        views.along_the_way(model, seen, [path[:1]], path[0])


def groups_of_rows(count=240, wide=7):
    rng = np.random.default_rng(5)
    group = np.arange(count) % 3
    x = 4 * rng.normal(size=(3, wide))[group] + rng.normal(size=(count, wide))
    # Columns in other units must not count more.
    x = x * 10.0 ** np.arange(-3, wide - 3) + 5
    return Rows({f"x{k + 1}": x[:, k] for k in range(wide)}, np.zeros(count)), group


def test_the_map_by_main_directions_is_the_one_of_scikit_learn():
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    rows, _group = groups_of_rows()
    found = views.map_rows(rows, "pca")
    x = StandardScaler().fit_transform(np.column_stack(list(rows.columns.values())))
    theirs = PCA(2).fit(x)
    assert found["spread"] == pytest.approx(theirs.explained_variance_ratio_)
    ways = np.array(list(found["ways"].values()))
    assert np.abs(ways) == pytest.approx(np.abs(theirs.components_.T), abs=1e-9)
    assert np.abs(found["places"]) == pytest.approx(np.abs(theirs.transform(x)), abs=1e-8)


def test_the_map_by_nearness_keeps_groups_and_neighbours_together():
    from sklearn.manifold import trustworthiness
    from sklearn.metrics import silhouette_score

    rows, group = groups_of_rows()
    found = views.map_rows(rows, "umap")
    places = np.array(found["places"])
    assert silhouette_score(places, group) > 0.6
    x = views.even(rows.columns)
    assert trustworthiness(x, places, n_neighbors=10) > 0.9
    assert 0 < found["kept"] <= 1 and found["rows"] == len(places) == 240


def test_a_map_needs_two_columns_and_a_constant_one_does_no_harm():
    rng = np.random.default_rng(0)
    one = Rows({"x1": rng.normal(size=30)}, np.zeros(30))
    with pytest.raises(InvalidInput):
        views.map_rows(one, "pca")
    flat = Rows(
        {"x1": rng.normal(size=30), "x2": np.full(30, 4.0), "x3": rng.normal(size=30)},
        np.zeros(30),
    )
    assert np.isfinite(views.map_rows(flat, "pca")["places"]).all()


def _columns_of(*given):
    columns = own_data.checked_columns(list(given))
    shape = own_data.Shape(columns=columns)
    return own_data.make(" + ".join(name for name, *_ in given), len(given), 400, 0, 0, 3, 0, shape)


def test_a_column_has_the_kind_of_numbers_it_was_asked_for():
    seen, _new = _columns_of(
        ("age", 17.5, 65.2, "whole"), ("smokes", 0, 1, "two"), ("bmi", 18, 40, "even")
    )
    age, smokes, bmi = (seen.columns[name] for name in ("age", "smokes", "bmi"))
    assert set(age) <= set(range(18, 66)) and {age.min(), age.max()} == {18, 65}
    assert set(smokes) == {0, 1} and 0.4 < smokes.mean() < 0.6
    assert bmi.min() >= 18 and bmi.max() <= 40 and np.unique(bmi).size == bmi.size
    assert seen.y == pytest.approx(age + smokes + bmi)


def test_every_whole_number_comes_as_often():
    seen, _new = _columns_of(("die", 1, 6, "whole"))
    counts = np.unique(seen.columns["die"], return_counts=True)[1]
    assert counts.size == 6 and counts.min() > 400 / 6 * 0.6


def test_a_column_of_whole_numbers_needs_two_of_them():
    with pytest.raises(InvalidInput, match="two whole numbers"):
        own_data.checked_columns([("age", 1.2, 2.4, "whole")])


def test_a_row_of_a_table_keeps_its_place():
    rows = Rows({"x": np.arange(6.0)}, np.arange(6.0), places=np.arange(6))
    some = rows.take([4, 1])
    assert some.places.tolist() == [4, 1] and some.columns["x"].tolist() == [4, 1]
    assert Rows({"x": np.arange(3.0)}, np.arange(3.0)).take([0]).places is None
