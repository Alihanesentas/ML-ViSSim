import subprocess
import sys

import numpy as np
import pytest
from sklearn.datasets import make_regression

from services.data.data_service import MAX_DATASETS, DataService, noisy_line

CSV = "km,note,litres\n100,a,8\n200,b,13\n300,c,18.5\n"


@pytest.fixture
def service():
    return DataService()


@pytest.mark.parametrize("pattern", ["line", "curve", "wave", "classes"])
def test_the_same_seed_gives_the_same_points(service, pattern):
    first, again = (service.generate(pattern, seed=5) for _ in range(2))
    other = service.generate(pattern, seed=6)
    assert (first.y == again.y).all() and not (first.x == other.x).all()
    assert first.task == ("classification" if pattern == "classes" else "regression")


def test_the_same_request_gives_the_same_id_in_every_program(service):
    ids = [
        one.generate("line", noise=0.1 * k).id for one in (service, DataService()) for k in (1, 2)
    ]
    assert ids[:2] == ids[2:] and ids[0] != ids[1]
    plain, scaled = (service.load_user_data(CSV, y_column="litres", standardize=s) for s in (0, 1))
    assert plain.id != scaled.id and (service.get_data(plain.id).x == plain.x).all()


def test_outliers_are_far_away(service):
    clean = service.generate("line", 100, noise=0, outliers=0)
    dirty = service.generate("line", 100, noise=0, outliers=0.1)
    assert (np.abs(dirty.y - clean.y) > 3.9).sum() == 10


def test_columns_by_name(service):
    data = service.load_user_data(CSV, x_column="litres", y_column="km", standardize=False)
    assert data.x.tolist() == [8, 13, 18.5]
    assert data.y.tolist() == [100, 200, 300]


def test_original_units_can_be_restored(service):
    data = service.load_user_data("x,y\n100,8\n200,13\n300,18.5")
    assert data.x.mean() == pytest.approx(0) and data.x.std() == pytest.approx(1)
    assert data.x_scale.shift + data.x_scale.scale * data.x == pytest.approx([100, 200, 300])
    assert data.y_scale.shift + data.y_scale.scale * data.y == pytest.approx([8, 13, 18.5])


@pytest.mark.parametrize(
    "content",
    [
        "x;y\n1,5;2\n2,5;4\n",  # decimal commas
        "\ufeffx,y\r\n1.5,2\r\n2.5,4\r\n",  # as Excel saves it
        "1.5\t2\n2.5\t4",  # tabs, no header
        "x,y\n1.5,2\n\n,7\n2.5,4\n",  # an empty line and an empty cell
    ],
)
def test_ways_to_write_the_same_table(service, content):
    data = service.load_user_data(content, standardize=False)
    assert data.x.tolist() == [1.5, 2.5] and data.y.tolist() == [2, 4]


def test_two_different_targets_are_classes(service):
    data = service.load_user_data("x,y\n1,5\n2,5\n3,9\n4,9")
    assert data.y.tolist() == [0, 0, 1, 1]


@pytest.mark.parametrize(
    ("content", "columns", "message"),
    [
        ("x,y\n1,a\n2,3", {}, "No number"),
        ("x,y\n1,nan\n2,3", {}, "No number"),
        ("x,y\n1,1e300\n2,3", {}, "No number"),
        ("x,y\n1,2", {}, "at least two"),
        ("x\n1\n2", {}, "Every row"),
        ("x,y\n1,2\n1,3", {}, "same value"),
        ("\n\n", {}, "empty"),
        (CSV, {"x_column": "miles"}, "Found: km, note, litres"),
        ("1,2\n3,4", {"x_column": "x"}, "no column names"),
    ],
)
def test_bad_tables_are_explained(client, content, columns, message):
    answer = client.post("/import_data", json={"content": content} | columns)
    assert answer.status_code == 400
    assert message in answer.get_json()["error"]


def test_old_datasets_make_room(service):
    first = service.generate()
    for seed in range(MAX_DATASETS):
        last = service.generate(samples=10, seed=seed)
    kept = [data.id for data in service]
    assert len(kept) == MAX_DATASETS
    assert "default_data" in kept and last.id in kept and first.id not in kept


def test_data_from_a_formula(post, client):
    body = {"pattern": "own", "formula": "sin(2x) + x/2", "noise": 0, "samples": 50}
    points = client.get("/data", query_string={"data_id": post("/generate_data", **body)["id"]})
    x, y = (np.array(points.get_json()[axis]) for axis in "xy")
    assert y == pytest.approx(np.sin(2 * x) + x / 2, rel=1e-14)
    for formula, message in {
        "a * x": "only depend on x, not on a",
        "log(x)": "no usable value at x",
        "x +": "ends too early",
        "": "is empty",
    }.items():
        answer = client.post("/generate_data", json=body | {"formula": formula})
        assert answer.status_code == 400
        assert message in answer.get_json()["error"]


def test_the_default_data_is_that_of_scikit_learn():
    x, y = make_regression(n_samples=3000, n_features=1, noise=40, bias=1, random_state=42)
    assert np.array_equal(noisy_line(), (x[:, 0], y))


def test_heavy_packages_are_loaded_only_when_they_are_needed():
    # The browser version downloads every package that is imported.
    code = "import sys, app; app.create_app(); print({'scipy', 'sklearn'} & set(sys.modules))"
    found = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert found.stdout.strip() == "set()"
