"""The clustering of the introduction is calculated in the page. It is that of the backend, step by step."""

from base64 import b64decode

import numpy as np
import pytest
from test_page import address, browser  # noqa: F401

from services.clusters.cluster_service import ClusterService, Search
from services.data.cluster_data import Cloud, Recipe, make_cloud
from tests.unit.record_slides import cloud

FEW = np.array([[0.1, 0.2], [0.1, 0.2], [0.9, -0.4], [-1.0, 0.7], [0.15, 0.2]])
CLOUDS = {
    "recorded": cloud(),
    "blobs": make_cloud(Recipe(rows=200, groups=5, spread=0.25, uneven=0.6, unlike=0.7, seed=3)),
    "strays": make_cloud(Recipe(rows=150, groups=3, stretch=9, strays=0.2, seed=1)),
    "few": Cloud(FEW, np.array([0, 0, 1, 1, -1]), 2.0),
}
STEPS = """async ([method, x, starts]) => {
    const live = await import("/js/intro/live/clusters.js"), found = live[method](Float64Array.from(x), starts);
    const plain = (one) => Object.fromEntries(Object.entries(one).map(([name, v]) => [name, v.length && v.map ? [...v] : v]));
    return { settled: found.settled, frames: found.frames.map(plain) };
}"""
AGREES = """async ([made, labels]) => (await import("/js/intro/live/clusters.js")).agreement(made, labels)"""


@pytest.fixture(scope="module")
def page(browser, address):  # noqa: F811
    page = browser.new_page()
    page.goto(f"{address}intro.html")
    yield page
    page.close()


def backend(of, method, groups, seed):
    found = ClusterService().find(of, Search(method=method, groups=groups, seed=seed))
    return found, found["frames"], np.array(found["frames"][0]["centres"]).ravel().tolist()


@pytest.mark.parametrize(("groups", "seed"), [(1, 0), (2, 1), (4, 6), (5, 3), (8, 2)])
@pytest.mark.parametrize("name", CLOUDS)
def test_k_means_is_the_same_step_by_step(page, name, groups, seed):
    of = CLOUDS[name]
    groups = min(groups, len(of.x))
    found, frames, starts = backend(of, "means", groups, seed)
    labels = np.frombuffer(b64decode(found["labels"]), "u1").reshape(len(frames), -1)
    live = page.evaluate(STEPS, ["means", of.x.ravel().tolist(), starts])
    assert live["settled"] == found["settled"]
    assert [one["did"] for one in live["frames"]] == [one["did"] for one in frames]
    for mine, theirs, own in zip(live["frames"], frames, labels, strict=True):
        assert mine["centres"] == pytest.approx(np.ravel(theirs["centres"]).tolist(), abs=1e-12)
        assert mine["labels"] == own.tolist() and mine["changed"] == theirs["changed"]
        assert mine["score"] == pytest.approx(theirs["score"], rel=1e-11, abs=1e-12)
    same = page.evaluate(AGREES, [of.made.tolist(), live["frames"][-1]["labels"]])
    assert same == pytest.approx(frames[-1]["agreement"], abs=1e-12)


@pytest.mark.parametrize(("groups", "seed"), [(1, 0), (2, 1), (4, 6), (6, 3), (8, 2)])
@pytest.mark.parametrize("name", CLOUDS)
def test_the_mixture_is_the_same_step_by_step(page, name, groups, seed):
    of = CLOUDS[name]
    groups = min(groups, len(of.x))
    found, frames, starts = backend(of, "mixture", groups, seed)
    parts = np.frombuffer(b64decode(found["parts"]), "<f4").reshape(len(frames), -1, groups)
    live = page.evaluate(STEPS, ["mixture", of.x.ravel().tolist(), starts])
    assert live["settled"] == found["settled"] and len(live["frames"]) == len(frames)
    for mine, theirs, part in zip(live["frames"], frames, parts, strict=True):
        for what in ("centres", "shares"):
            assert mine[what] == pytest.approx(np.ravel(theirs[what]).tolist(), abs=1e-8)
        spreads = np.array(theirs["spreads"])
        flat = np.stack([spreads[:, 0, 0], spreads[:, 0, 1], spreads[:, 1, 1]], axis=1)
        assert mine["spreads"] == pytest.approx(flat.ravel().tolist(), abs=1e-8)
        assert mine["score"] == pytest.approx(theirs["score"], abs=1e-9)
        sure = np.sort(part, axis=1)[:, -1] - np.sort(part, axis=1)[:, -2:].min(axis=1) > 1e-5
        if groups > 1:
            assert (np.array(mine["labels"]) == part.argmax(axis=1))[sure].all()


@pytest.mark.parametrize(
    ("near", "enough"), [(0.01, 5), (0.05, 3), (0.13, 5), (0.13, 12), (0.25, 5), (0.6, 2), (3, 1)]
)
@pytest.mark.parametrize("name", CLOUDS)
def test_dbscan_is_the_same_in_every_event(page, name, near, enough):
    of = CLOUDS[name]
    found = ClusterService().find(of, Search(method="density", near=near, enough=enough))
    live = page.evaluate(
        """async ([x, near, enough, made]) => {
            const live = await import("/js/intro/live/clusters.js"), found = live.density(Float64Array.from(x), near, enough);
            return { ...found, labels: [...found.labels], counts: [...found.counts], agreement: live.agreement(made, found.labels) };
        }""",
        [of.x.ravel().tolist(), near, enough, of.made.tolist()],
    )
    assert live["events"] == [list(one) for one in found["events"]]
    assert live["counts"] == found["counts"] and live["groups"] == found["groups"]
    assert live["agreement"] == pytest.approx(found["agreements"][-1], abs=1e-12)
