"""The recorded files behind the slides: they hold what the words beside them say."""

import json
from base64 import b64decode

import numpy as np
import pytest

from app import WEB_CLIENT
from labs.ants import BERLIN, UNIT, distances, length, shortest
from models.activations import ACTIVATIONS
from services.data.plane_data import make_points
from services.data.shapes import Shape
from services.networks.training_service import Net

FOLDER = WEB_CLIENT / "assets" / "slides"


def read(name):
    return json.loads((FOLDER / f"{name}.json").read_text("utf-8"))


def test_the_files_are_small():
    assert {file.stem for file in FOLDER.iterdir()} == {"fold", "noise", "ants", "spring", "own"}
    assert all(file.stat().st_size < 160_000 for file in FOLDER.iterdir())


def test_the_network_separates_new_points():
    file = read("fold")
    net = Net(tuple(file["sizes"][1:-1]), ACTIVATIONS[file["activation"]])
    numbers = np.zeros(net.count)
    for (into, shift), weights, shifts in zip(
        net.parts(numbers), file["frame"]["weights"], file["frame"]["shifts"], strict=True
    ):
        into[...], shift[...] = weights, shifts
    # Points that neither the training nor the recorded score has seen.
    new = make_points("spirals", 2000, 0.03, 0, 99)
    right = ((net.outputs(numbers, new.x)[-1][:, 0] > 0) == (new.y == 1)).mean()
    assert right == pytest.approx(file["right"], abs=0.02) and right > 0.97


def test_the_points_end_on_the_shape():
    file = read("noise")
    path = np.frombuffer(b64decode(file["path"]), dtype="<i2")
    path = path.reshape(len(file["levels"]), file["count"], 2) / 32767 * file["reach"]
    away = Shape(name="butterfly", text="", drawing=(), noise=0).away
    first, end = (np.median(away(path[k])) for k in (0, -1))
    assert end < 0.05 and first > 3 * end
    assert file["kept"][0] < 0.01 and file["kept"][-1] == 1


def test_the_best_tour_is_as_long_as_it_says():
    file = read("ants")
    cities = (BERLIN - [880, 590]) / UNIT
    assert np.array(file["cities"]) == pytest.approx(cities, abs=1e-3)
    table, (known, _) = distances(cities), shortest(tuple(map(tuple, cities)))
    assert known * UNIT == pytest.approx(7544, abs=1)
    for frame in file["frames"]:
        assert sorted(frame["tour"][:-1]) == list(range(52))
        longer = 100 * (length(table, np.array(frame["tour"][:-1])) / known - 1)
        assert longer == pytest.approx(float(frame["longer"].split()[0]), abs=0.06)


def test_the_equation_helps_where_nothing_was_measured():
    file = read("spring")
    t, truth = np.array(file["t"]), np.array(file["truth"])
    # The solution of u'' + 0.6u' + 4u = 0 that begins at 1 and at rest
    fast = np.sqrt(4 - 0.09)
    exact = np.exp(-0.3 * t) * (np.cos(fast * t) + 0.3 / fast * np.sin(fast * t))
    assert truth == pytest.approx(exact, abs=1e-3)
    assert len(file["seen"]["t"]) == 12
    late = t > file["until"]
    off = {
        name: np.sqrt(np.mean((np.array(guess[-1]) - exact)[late] ** 2))
        for name, guess in file["guesses"].items()
    }
    assert off["physics"] < 0.03 and off["plain"] > 0.2


def test_the_model_does_well_on_new_rows():
    file = read("own")
    x, y = (np.array(file["new"][axis]) for axis in "xy")
    for run in file["runs"]:
        w = dict(zip(file["names"], run["weights"][-1], strict=True))
        p = w["c"] + sum(w[f"v{i}"] * np.tanh(w[f"a{i}"] * x + w[f"b{i}"]) for i in (1, 2, 3))
        assert 1 - np.mean((p - y) ** 2) / np.var(y) == pytest.approx(run["new"]["value"], abs=5e-3)
