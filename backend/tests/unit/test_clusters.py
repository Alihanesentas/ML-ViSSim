"""Finding groups: every step is right, nothing gets worse, and scikit-learn finds the same."""

import re
from base64 import b64decode
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import multivariate_normal
from sklearn import metrics
from sklearn.cluster import DBSCAN, KMeans
from sklearn.mixture import GaussianMixture

from services.clusters import cluster_steps as steps
from services.clusters.cluster_scores import rand_index, score_count, silhouette, try_many_starts
from services.clusters.cluster_service import AROUND, SIDE, ClusterService, Search
from services.data.cluster_data import ADDED, KINDS, STRAY, Recipe, make_cloud

SKLEARN_SHAPES = {"full": "full", "diagonal": "diag", "round": "spherical"}
CLOUDS = {
    "blobs": make_cloud(Recipe(rows=240, groups=5, spread=0.25, uneven=0.6, unlike=0.7, seed=3)),
    "long": make_cloud(Recipe(rows=200, groups=3, stretch=9, strays=0.1, seed=1)),
    "moons": make_cloud(Recipe(kind="moons", rows=150, seed=2)),
}


def find(cloud, **search):
    return ClusterService().find(cloud, Search(**search))


def unpack(text, kind, *shape):
    return np.frombuffer(b64decode(text), kind).reshape(*shape)


@pytest.mark.parametrize(
    "file", ["cluster_data", "cluster_steps", "cluster_scores", "cluster_service"]
)
def test_nothing_but_numpy_is_needed(file):
    # The app also runs inside the browser, where scipy and scikit-learn are large downloads.
    text = next((Path(__file__).parents[2] / "services").rglob(f"{file}.py")).read_text()
    assert not re.search(r"scipy|sklearn|threading", text)


# ---- The points


def test_blobs_are_what_was_asked_for():
    cloud = make_cloud(Recipe(rows=600, groups=1, spread=0.2, stretch=4, seed=5))
    lengths = np.sqrt(np.linalg.eigvalsh(np.cov(cloud.x.T)))
    assert lengths == pytest.approx([0.1, 0.4], rel=0.1)
    uneven = make_cloud(Recipe(rows=555, groups=4, uneven=1, strays=0.2, seed=1)).made
    sizes = np.bincount(uneven[uneven >= 0])
    assert sizes.sum() == 444 and (uneven == STRAY).sum() == 111
    assert sizes[-1] == pytest.approx(sizes[0] / 10, abs=2)
    wide = make_cloud(Recipe(rows=600, groups=2, spread=0.1, unlike=1, seed=1))
    # Around its own middle, the wide blob is six times as wide.
    widths = sorted(wide.x[wide.made == g].std(axis=0).mean() for g in (0, 1))
    assert widths[1] / widths[0] == pytest.approx(6, rel=0.15)


@pytest.mark.parametrize("kind", KINDS)
def test_the_same_recipe_gives_the_same_points(kind):
    recipe = Recipe(kind=kind, rows=50, strays=0.1, added=((1, 2), (-1.5, 0)))
    one, two = make_cloud(recipe), make_cloud(recipe)
    assert (one.x == two.x).all() and np.abs(one.x).max() <= one.reach
    assert one.made[-2:].tolist() == [ADDED, ADDED] and one.x[-2:].tolist() == [[1, 2], [-1.5, 0]]


# ---- k-means


def test_one_round_of_k_means_by_hand():
    x = np.array([[0, 0], [0, 2], [10, 0], [10, 4], [4, 0]], dtype=float)
    cloud = make_cloud(Recipe(kind="own", added=tuple(map(tuple, (x / 5).tolist()))))
    frames = find(cloud, groups=2, start="own", centres=((0, 0), (1, 0)))["frames"]
    # Distances are divided by 5, so squares are divided by 25. The last point joins the second.
    assert [f["did"] for f in frames] == ["start", "move", "join", "move"]
    assert frames[0]["score"] == pytest.approx((0 + 4 + 25 + 25 + 16 + 1) / 25)
    assert np.array(frames[1]["centres"]) * 5 == pytest.approx(np.array([[0, 1], [8, 4 / 3]]))
    assert frames[2]["changed"] == 1 and frames[2]["shares"] == [0.6, 0.4]
    assert np.array(frames[3]["centres"]) * 5 == pytest.approx(np.array([[4 / 3, 2 / 3], [10, 2]]))


@pytest.mark.parametrize("cloud", CLOUDS.values(), ids=CLOUDS)
@pytest.mark.parametrize("start", steps.STARTS)
def test_k_means_never_gets_worse_and_ends_like_scikit_learn(cloud, start):
    for seed in range(4):
        found = find(cloud, groups=5, start=start, seed=seed)
        frames, x = found["frames"], cloud.x
        scores = [f["score"] for f in frames]
        assert all(b <= a * (1 + 1e-14) for a, b in zip(scores, scores[1:], strict=False))
        assert found["settled"]
        labels = unpack(found["labels"], "u1", len(frames), len(x))
        for frame, own in zip(frames, labels, strict=True):
            centres = np.array(frame["centres"])
            assert frame["score"] == pytest.approx(((x - centres[own]) ** 2).sum(), rel=1e-12)
            if frame["did"] != "move":
                away = np.linalg.norm(x[:, None] - centres, axis=2)
                assert (own == away.argmin(axis=1)).all()
        begin = np.array(frames[0]["centres"])
        same = KMeans(5, init=begin, n_init=1, tol=0, algorithm="lloyd").fit(x)
        assert scores[-1] == pytest.approx(same.inertia_, rel=1e-12)
        assert same.cluster_centers_ == pytest.approx(np.array(frames[-1]["centres"]), abs=1e-12)
        assert (labels[-1] == same.labels_).all()


def test_a_centre_without_points_stays():
    cloud = CLOUDS["moons"]
    frames = find(cloud, groups=2, start="own", centres=((0, 0), (5, 5)))["frames"]
    assert frames[-1]["centres"][1] == [5, 5] and frames[-1]["shares"] == [1, 0]
    assert frames[-1]["centres"][0] == pytest.approx(cloud.x.mean(axis=0), abs=1e-14)


def test_k_means_plus_plus_prefers_far_points():
    # Of 11 points, 10 lie together. The one far away is nearly sure to be among the first two.
    x = np.concatenate([np.random.default_rng(0).normal(size=(10, 2)) * 0.01, [[9, 9]]])
    assert all(steps.first_centres(x, 2, "spread", seed).max() == 9 for seed in range(100))
    plain = sum(steps.first_centres(x, 2, "random", seed).max() == 9 for seed in range(1000))
    assert plain / 1000 == pytest.approx(2 / 11, abs=0.04)
    same = np.ones((4, 2))
    assert steps.first_centres(same, 3, "spread", 0).shape == (3, 2)


# ---- The mixture


@pytest.mark.parametrize("cloud", CLOUDS.values(), ids=CLOUDS)
@pytest.mark.parametrize("shape", steps.SHAPES)
@pytest.mark.parametrize("narrowest", [0.001, 0.15])
def test_the_likelihood_never_gets_worse(cloud, shape, narrowest):
    for groups, seed in ((1, 0), (3, 1), (7, 2)):
        search = {"groups": groups, "seed": seed, "start": "random", "most": 200}
        found = find(cloud, method="mixture", shape=shape, narrowest=narrowest, **search)
        scores = np.array([f["score"] for f in found["frames"]])
        assert (np.diff(scores) >= -1e-13).all()
        for frame in found["frames"]:
            spreads = np.array(frame["spreads"])
            assert np.linalg.eigvalsh(spreads).min() >= narrowest**2 * (1 - 1e-9)
            assert sum(frame["shares"]) == pytest.approx(1, abs=1e-12)


@pytest.mark.parametrize("shape", steps.SHAPES)
def test_the_numbers_of_a_step_agree_with_the_textbook(shape):
    cloud = CLOUDS["blobs"]
    x, k = cloud.x, 3
    found = find(cloud, method="mixture", groups=k, shape=shape, narrowest=0.001, most=7)
    frames = found["frames"]
    parts = unpack(found["parts"], "<f4", len(frames), len(x), k)
    for frame, own in zip(frames, parts, strict=True):
        each = np.stack(
            [
                share * multivariate_normal(centre, spread).pdf(x)
                for share, centre, spread in zip(
                    frame["shares"], frame["centres"], frame["spreads"], strict=True
                )
            ],
            axis=1,
        )
        assert own == pytest.approx(each / each.sum(axis=1, keepdims=True), abs=1e-6)
        assert frame["score"] == pytest.approx(np.log(each.sum(axis=1)).mean(), abs=1e-12)
    # The new group is the weighted mean and spread for the memberships of the step before.
    own, after = parts[3].astype(float), frames[4]
    for g in range(k):
        centre = np.average(x, axis=0, weights=own[:, g])
        spread = np.cov(x.T, aweights=own[:, g], bias=True)
        if shape != "full":
            spread = np.diag(np.diag(spread))
        if shape == "round":
            spread = np.eye(2) * np.trace(spread) / 2
        assert after["centres"][g] == pytest.approx(centre, abs=1e-6)
        assert np.array(after["spreads"][g]) == pytest.approx(spread, abs=1e-6)


@pytest.mark.parametrize("cloud", CLOUDS.values(), ids=CLOUDS)
@pytest.mark.parametrize("shape", steps.SHAPES)
def test_the_mixture_ends_like_scikit_learn(cloud, shape):
    x, k, most = cloud.x, 3, 60
    found = find(cloud, method="mixture", groups=k, shape=shape, narrowest=0.001, most=most)
    first, last, taken = found["frames"][0], found["frames"][-1], len(found["frames"]) - 1
    variance = x.var(axis=0).mean() / k
    precision = {
        "full": np.broadcast_to(np.eye(2) / variance, (k, 2, 2)),
        "diagonal": np.full((k, 2), 1 / variance),
        "round": np.full(k, 1 / variance),
    }[shape]
    same = GaussianMixture(
        k,
        covariance_type=SKLEARN_SHAPES[shape],
        weights_init=np.full(k, 1 / k),
        means_init=first["centres"],
        precisions_init=precision,
        reg_covar=0,
        tol=0,
        max_iter=taken,
    )
    with pytest.warns(match="did not converge"):
        same.fit(x)
    assert last["score"] == pytest.approx(same.score(x), abs=1e-10)
    assert np.array(last["centres"]) == pytest.approx(same.means_, abs=1e-8)
    assert last["shares"] == pytest.approx(same.weights_, abs=1e-8)
    spreads = np.array(last["spreads"])
    if shape == "diagonal":
        spreads = np.diagonal(spreads, axis1=1, axis2=2)
    if shape == "round":
        spreads = spreads[:, 0, 0]
    assert spreads == pytest.approx(same.covariances_, abs=1e-8)
    assert found["bic"] == pytest.approx(same.bic(x), rel=1e-10)


def test_far_away_nothing_becomes_zero():
    # In plain numbers, every density here is 0 and the memberships would be 0 / 0.
    x = np.array([[0.0, 0.0], [100.0, 0.0]])
    mixture = steps.first_mixture(x, np.array([[0.0, 0], [1, 0]]), 0.001)
    mixture = (mixture[0], mixture[1], np.stack([np.eye(2) * 1e-4] * 2))
    parts, logs = steps.expect(x, mixture)
    assert parts[1].tolist() == [0, 1] and np.isfinite(logs).all()


# ---- DBSCAN


@pytest.mark.parametrize("cloud", CLOUDS.values(), ids=CLOUDS)
@pytest.mark.parametrize(("near", "enough"), [(0.1, 3), (0.2, 5), (0.25, 12), (3, 1), (0.01, 4)])
def test_dbscan_finds_the_groups_of_scikit_learn(cloud, near, enough):
    found, x = find(cloud, method="density", near=near, enough=enough), cloud.x
    same = DBSCAN(eps=near, min_samples=enough).fit(x)
    labels, seen = np.full(len(x), -1), set()
    core = set(same.core_sample_indices_.tolist())
    for point, source, group, what in found["events"]:
        if what == "stray":
            assert point not in core and point not in seen
            seen.add(point)
            continue
        assert labels[point] == -1
        labels[point] = group
        assert (what in ("first", "core")) == (point in core)
        if what == "first":
            assert group == labels.max()
        else:
            # It is reached from a core point of the same group, which was itself reached before.
            assert source in core and labels[source] == group
            assert np.linalg.norm(x[source] - x[point]) <= near
    assert (labels == same.labels_).all()
    assert found["groups"] == same.labels_.max() + 1
    away = np.linalg.norm(x[:, None] - x, axis=2)
    assert found["counts"] == (away <= near).sum(axis=1).tolist()
    assert sum(d <= near for d in found["distances"]) == len(core)


# ---- Pictures of the plane


def test_the_surfaces_are_those_of_the_real_functions():
    cloud = CLOUDS["blobs"]
    line = np.linspace(-1, 1, SIDE) * cloud.reach * AROUND
    row, column = 11, 30
    place = np.array([line[column], -line[row]])
    at = row * SIDE + column

    means = find(cloud, groups=4, surface=True)
    count = len(means["frames"])
    field = unpack(means["field"], "<f4", count, SIDE * SIDE)
    owners = unpack(means["owners"], "u1", count, SIDE * SIDE)
    squares = ((place - np.array(means["frames"][-1]["centres"])) ** 2).sum(axis=1)
    assert field[-1, at] == pytest.approx(squares.min(), rel=1e-6)
    assert owners[-1, at] == squares.argmin()
    heights = unpack(means["heights"], "<f4", count, len(cloud.x))
    assert heights.sum(axis=1) == pytest.approx([f["score"] for f in means["frames"]], rel=1e-5)

    mixture = find(cloud, method="mixture", groups=4, surface=True)
    frame, count = mixture["frames"][5], len(mixture["frames"])
    each = [
        share * multivariate_normal(centre, spread).pdf(place)
        for share, centre, spread in zip(
            frame["shares"], frame["centres"], frame["spreads"], strict=True
        )
    ]
    field = unpack(mixture["field"], "<f4", count, SIDE * SIDE)
    owners = unpack(mixture["owners"], "u1", count, SIDE * SIDE, 4)
    assert field[5, at] == pytest.approx(sum(each), rel=1e-5)
    assert owners[5, at] / 255 == pytest.approx(np.array(each) / sum(each), abs=0.51 / 255)

    assert frame["peaks"][2] == pytest.approx(
        sum(
            share * multivariate_normal(centre, spread).pdf(frame["centres"][2])
            for share, centre, spread in zip(
                frame["shares"], frame["centres"], frame["spreads"], strict=True
            )
        )
    )

    density = find(cloud, method="density", near=0.3, surface=True)
    field = unpack(density["field"], "<f4", SIDE * SIDE)
    assert field[at] == (np.linalg.norm(cloud.x - place, axis=1) <= 0.3).sum()


# ---- Scores


def test_the_scores_agree_with_scikit_learn():
    rng = np.random.default_rng(0)
    for x, k in ((CLOUDS["blobs"].x, 5), (CLOUDS["long"].x, 2), (rng.normal(size=(9, 2)), 6)):
        labels = rng.permutation(np.arange(len(x)) % k)
        labels[0] = k  # a group with a single point
        near = steps.join(x, x[:k])[0]
        for some in (labels, near):
            assert silhouette(x, some) == pytest.approx(metrics.silhouette_score(x, some))
        assert rand_index(labels, near) == pytest.approx(metrics.adjusted_rand_score(labels, near))
    assert silhouette(x, np.zeros(9, dtype=int)) is None
    assert rand_index(near, (near + 1) % 6) == 1


@pytest.mark.parametrize("method", ["means", "mixture"])
def test_every_one_of_many_starts_is_a_real_search(method):
    cloud = CLOUDS["blobs"]
    result = try_many_starts(cloud.x, 5, method, "full", 0.03, 12)
    for start, runs in result["starts"].items():
        for seed in (0, 7, 11):
            alone = find(cloud, method=method, groups=5, start=start, seed=seed, most=200)
            assert runs["scores"][seed] == pytest.approx(alone["frames"][-1]["score"], rel=1e-10)
    everything = sum((runs["scores"] for runs in result["starts"].values()), [])
    best = min(everything) if method == "means" else max(everything)
    assert result["best"] == best == result["results"][0]["score"]
    assert sum(sum(r["counts"].values()) for r in result["results"]) <= 24
    first = result["results"][0]
    alone = find(cloud, method=method, groups=5, start=first["start"], seed=first["seed"], most=200)
    assert first["centres"] == pytest.approx(np.array(alone["frames"][-1]["centres"]), abs=1e-9)


def test_a_random_start_gets_stuck_more_often():
    cloud = make_cloud(Recipe(rows=300, groups=6, spread=0.12, seed=0))
    starts = try_many_starts(cloud.x, 6, "means", "full", 0.03, 100)["starts"]
    assert starts["random"]["stuck"] > 0.4 > starts["spread"]["stuck"] + 0.1


def test_the_scores_find_the_number_of_groups():
    cloud = make_cloud(Recipe(rows=300, groups=4, spread=0.15, seed=0))
    scores = [score_count(cloud.x, groups, "full", 0.03, 6) for groups in range(1, 9)]
    assert min(scores, key=lambda s: s["bic"])["groups"] == 4
    assert max(scores[1:], key=lambda s: s["silhouette"])["groups"] == 4
    assert np.all(np.diff([s["inertia"] for s in scores]) < 0)
    assert scores[0]["silhouette"] is None


# ---- What each method can and cannot do


def test_what_the_examples_say_is_true():
    long = make_cloud(Recipe(rows=300, groups=3, spread=0.13, stretch=12, seed=7))
    means = find(long, groups=3)["frames"][-1]["agreement"]
    mixture = find(long, method="mixture", groups=3)["frames"][-1]["agreement"]
    assert means < 0.8 < 0.97 < mixture
    moons = make_cloud(Recipe(kind="moons", rows=300, noise=0.08))
    others = [find(moons, method=m, groups=2)["frames"][-1] for m in ("means", "mixture")]
    assert max(f["agreement"] for f in others) < 0.8
    assert find(moons, method="density", near=0.2)["agreements"][-1] == 1
    mixed = make_cloud(Recipe(rows=400, groups=5, spread=0.15, unlike=1, seed=33))
    nears = np.geomspace(0.03, 0.5, 12)
    best = max(find(mixed, method="density", near=near)["agreements"][-1] for near in nears)
    assert best < 0.85 < 0.95 < find(mixed, method="mixture", groups=5)["frames"][-1]["agreement"]


# ---- Over HTTP


def test_over_http(client, post):
    choices = client.get("/group_choices").get_json()
    assert {"kind", "method", "start", "shape"} == set(choices)
    body = {"method": "mixture", "groups": 3, "added": [[0, 1.5]], "rows": 40}
    assert post("/find_groups", **body) == post("/find_groups", **body)
    assert post("/find_groups", **body, seed=1) != post("/find_groups", **body)
    assert post("/find_groups", kind="own", groups=1, added=[[0, 0]])["frames"]
    assert post("/find_groups", kind="own", method="density", added=[[0, 0]])["groups"] == 0
    assert post("/try_group_starts")["count"] == 100
    assert post("/try_group_starts", method="mixture", groups=8, rows=600)["count"] == 10
    assert post("/score_groups", rows=30, groups=3)["groups"] == 3
    for path, wrong in (
        ("find_groups", {"kind": "cube"}),
        ("find_groups", {"kind": "own"}),
        ("find_groups", {"kind": "own", "groups": 2, "added": [[0, 0]]}),
        ("find_groups", {"groups": 9}),
        ("find_groups", {"rows": 100000}),
        ("find_groups", {"added": [[0, "1"]]}),
        ("find_groups", {"added": [[0, 9]]}),
        ("find_groups", {"added": [[0, 0]] * 201}),
        ("find_groups", {"start": "own", "centres": [[0, 0]]}),
        ("find_groups", {"near": 0, "method": "density"}),
        ("find_groups", {"narrowest": 0}),
        ("try_group_starts", {"method": "density"}),
        ("try_group_starts", {"kind": "own", "groups": 2, "added": [[0, 0]]}),
        ("score_groups", {"kind": "own", "groups": 2, "added": [[0, 0]]}),
    ):
        answer = client.post(f"/{path}", json=wrong)
        assert answer.status_code == 400 and answer.get_json()["error"], wrong
