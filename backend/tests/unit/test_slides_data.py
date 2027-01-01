"""The slides of the introduction play recorded runs. Here the backend calculates them again."""

import json
from base64 import b64decode

import numpy as np
import pytest

from app import WEB_CLIENT
from services.data.shapes import Shape
from tests.unit import record_slides as record

FILES = {name: record.FOLDER / f"{name}.json" for name in record.PARTS}
KEPT = {name: json.loads(file.read_text("utf-8")) for name, file in FILES.items()}
PAGE = (WEB_CLIENT / "intro.html").read_text("utf-8")


def unpacked(kept) -> np.ndarray:
    return np.frombuffer(b64decode(kept["values"]), dtype="<i2") / 32767 * kept["most"]


def test_the_networks_learn_as_shown():
    again = record.network()
    for shape, kept in KEPT["network"].items():
        found = again[shape]
        assert all(kept[name] == found[name] for name in ("sizes", "epochs", "x", "y"))
        # Two machines drift apart over hundreds of epochs, so the end may differ a little.
        early = len(unpacked(kept["path"])) // len(kept["epochs"]) * 10
        np.testing.assert_allclose(
            unpacked(kept["path"])[:early], unpacked(found["path"])[:early], atol=2e-2
        )
        assert kept["right"][-1] == pytest.approx(found["right"][-1], abs=0.02)
        assert kept["right"][-1] > 0.95


def test_only_density_finds_the_four_groups():
    kept, again = KEPT["clusters"], record.clusters()
    assert kept["points"] == again["points"] and kept["density"] == again["density"]
    for one, other in zip(kept["means"], again["means"], strict=True):
        np.testing.assert_allclose(one["centres"], other["centres"], atol=2e-3)
    for name in ("centres", "spreads", "shares"):
        np.testing.assert_allclose(
            kept["mixture"][-1][name], again["mixture"][-1][name], atol=5e-3
        )
    x, made = np.array(kept["points"]), record.cloud().made

    def whole(group) -> bool:
        """Whether both arcs are one group each."""
        arcs = [np.bincount(group[made == arc], minlength=5) for arc in (0, 1)]
        return all(one.max() > 0.97 * one.sum() for one in arcs)

    def nearest(centres):
        return np.linalg.norm(x[:, None] - np.array(centres)[None], axis=2).argmin(axis=1)

    def likely(one):
        off = x[:, None] - np.array(one["centres"])[None]
        inverse = np.linalg.inv(np.array(one["spreads"]))
        far = np.einsum("nki,kij,nkj->nk", off, inverse, off)
        return (np.log(one["shares"]) + np.log(np.linalg.det(inverse)) / 2 - far / 2).argmax(axis=1)

    density = np.full(len(x), 4)
    for row, group in kept["density"]["events"]:
        density[row] = group if group >= 0 else 4
    assert kept["density"]["groups"] == 4 and whole(density)
    assert not whole(nearest(kept["means"][-1]["centres"]))
    assert not whole(likely(kept["mixture"][-1]))


def test_umap_keeps_digits_of_a_kind_together():
    kept, again = KEPT["digits"], record.digits()
    assert all(kept[name] == again[name] for name in ("digit", "pixels", "steps"))
    path = unpacked(kept["path"]).reshape(len(kept["steps"]), -1, 2)
    np.testing.assert_allclose(path[0], unpacked(again["path"]).reshape(path.shape)[0], atol=1e-3)
    digit = np.array(list(kept["digit"]))

    def alike(places) -> float:
        """How many of the five nearest neighbours show the same digit."""
        far = np.linalg.norm(places[:, None] - places[None], axis=2)
        near = np.argsort(far, axis=1)[:, 1:6]
        return float((digit[near] == digit[:, None]).mean())

    assert alike(path[-1]) > 0.85 > 0.65 > alike(path[0])


def test_the_equation_helps_where_nothing_was_measured():
    kept = KEPT["spring"]
    assert len(kept["seen"][0]) == 12 and "twelve measurements" in PAGE
    assert max(kept["seen"][0]) <= kept["until"] < kept["t"][-1]
    t, truth = np.array(kept["t"]), np.array(kept["truth"])
    # u" + 0.6 u' + 4 u = 0 with u(0) = 1 and u'(0) = 0
    w = np.sqrt(4 - 0.09)
    exact = np.exp(-0.3 * t) * (np.cos(w * t) + 0.3 / w * np.sin(w * t))
    np.testing.assert_allclose(truth, exact, atol=2e-3)
    for name, most in (("physics", 0.02), ("plain", np.inf)):
        guess = unpacked(kept["guesses"][name]).reshape(len(kept["steps"]), -1)[-1]
        worst = np.abs(guess - truth)[t > kept["until"]].max()
        assert worst < most and (name == "physics" or worst > 1)


def test_the_noise_ends_in_the_heart():
    kept = KEPT["noise"]
    path = unpacked(kept["path"]).reshape(len(kept["kept"]), kept["count"], 2)
    heart = Shape(record.HEART["shape"], noise=0)

    def near(points) -> float:
        return float((heart.away(points) < 0.1).mean())

    assert near(path[-1]) > 0.9 > 0.4 > near(path[0])


def test_the_ants_come_close_to_the_shortest_tour():
    kept = KEPT["ants"]
    assert len(kept["cities"]) == 52 and "52 places" in PAGE
    for frame in kept["frames"]:
        assert sorted(frame["tour"][:52]) == list(range(52))
    first, last = (float(kept["frames"][k]["longer"].split()[0]) for k in (0, -1))
    assert last < 1 < first
