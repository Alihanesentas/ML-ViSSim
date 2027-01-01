"""The methods of the labs against scikit-learn, scipy, and what is known without them."""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import MeanShift, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, DotProduct, ExpSineSquared, Matern
from sklearn.linear_model import Lasso, Ridge
from sklearn.manifold._t_sne import _joint_probabilities
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.svm import SVR

from labs import LABS, curves, dimensions, nearness


def settings(lab, method, **other):
    one = LABS[lab]
    every = (*one.settings, *one.methods[method].settings)
    usual = {s.name: next(iter(s.options)) if hasattr(s, "options") else s.value for s in every}
    return SimpleNamespace(**{"added": [], **usual, **other})


def frames(lab, method, **other):
    s = settings(lab, method, **other)
    return s, list(LABS[lab].methods[method].run(s))


def solid(frame):
    """The curve of a frame: the widest line."""
    lines = [one for one in frame.layers if one["kind"] == "lines"]
    return np.array(max(lines, key=lambda one: one.get("width", 0))["paths"][0])[:, 1]


def around(frame):
    band = next(one for one in frame.layers if one["kind"] == "band")
    return (np.array(band["high"]) - np.array(band["low"])) / 4


NOISE = 0.3**2 + 1e-8
LINE = curves.LINE[:, None]


@pytest.mark.parametrize(
    ("kernel", "reference"),
    [
        ("smooth", RBF(0.4)),
        ("rough", Matern(0.4, nu=0.5)),
        ("again", ExpSineSquared(0.4, 2.1)),
    ],
)
def test_a_gaussian_process_is_that_of_scikit_learn(kernel, reference):
    s, all_frames = frames("curves", "gp", kernel=kernel, believed=0.3, height=1.4)
    x, y = curves._points(s)
    for k in (3, 25):
        model = GaussianProcessRegressor(
            ConstantKernel(1.4**2) * reference, alpha=NOISE, optimizer=None
        )
        mean, spread = model.fit(x[:k, None], y[:k]).predict(LINE, return_std=True)
        assert solid(all_frames[k]) == pytest.approx(mean, abs=1e-4)
        assert around(all_frames[k]) == pytest.approx(spread, abs=1e-4)


def test_bayesian_regression_is_a_gaussian_process_of_its_powers():
    """The same belief, calculated over the points instead of the weights."""
    s, all_frames = frames("curves", "bayes", believed=0.3, prior=2.0)
    x, y = curves._points(s)
    model = GaussianProcessRegressor(
        ConstantKernel(4) * DotProduct(1e-5), alpha=0.3**2, optimizer=None
    )
    powers = np.arange(s.degree + 1)
    model.fit(x[:, None] ** powers, y)
    mean, spread = model.predict(LINE**powers, return_std=True)
    assert solid(all_frames[-1]) == pytest.approx(mean, abs=1e-3)
    assert around(all_frames[-1]) == pytest.approx(spread, abs=1e-3)


@pytest.mark.parametrize(("method", "model"), [("ridge", Ridge), ("lasso", Lasso)])
def test_the_paths_are_those_of_scikit_learn(method, model):
    s, all_frames = frames("curves", method, degree=6)
    x, y = curves._points(s)
    table = x[:, None] ** np.arange(1, 7)
    table = (table - table.mean(axis=0)) / table.std(axis=0)
    prices = np.geomspace(s.most, 1e-4 if method == "ridge" else 1e-2, 61)
    for k in (5, 25, 45):
        more = {"tol": 1e-10, "max_iter": 200_000} if method == "lasso" else {}
        price = prices[k] / len(x) if method == "lasso" else prices[k]
        weights = model(alpha=price, **more).fit(table, y).coef_
        assert list(all_frames[k].marks["weights"].values()) == pytest.approx(weights, abs=2e-3)


def test_support_vector_regression_is_that_of_libsvm():
    s, all_frames = frames("curves", "tube")
    x, y = curves._points(s)
    model = SVR(C=s.cost, epsilon=s.tube, gamma=s.narrow, tol=1e-6).fit(x[:, None], y)
    assert solid(all_frames[-1]) == pytest.approx(model.predict(LINE), abs=5e-3)


def test_boosting_loses_as_much_as_in_scikit_learn():
    s, all_frames = frames("curves", "boosting", rows=40)
    x, y = curves._points(s)
    model = GradientBoostingRegressor(
        n_estimators=60, max_depth=2, learning_rate=0.2, random_state=0
    )
    losses = model.fit(x[:, None], y).train_score_
    mine = [frame.marks["distance"]["to the points"] ** 2 for frame in all_frames[1:]]
    assert mine == pytest.approx(losses, rel=1e-6)


@pytest.mark.parametrize("link", nearness.LINKS)
def test_joining_is_that_of_scipy(link):
    x = np.random.default_rng(0).normal(size=(60, 2))
    heights = [gap for _, _, gap in nearness.merges(x, link)]
    assert heights == pytest.approx(linkage(x, link)[:, 2], rel=1e-9)


def groups_of(frame):
    """The colours of the last layer that gives every point one."""
    return next(
        np.array(one["color"]) for one in frame.layers[::-1] if isinstance(one["color"], list)
    )


def test_mean_shift_finds_the_tops_of_scikit_learn():
    s, all_frames = frames("nearness", "uphill", window="sharp", width=0.7)
    x, _ = nearness._cloud(s)
    model = MeanShift(bandwidth=0.7, seeds=x).fit(x)
    assert len(model.cluster_centers_) == int(all_frames[-1].scores[0][0])
    assert adjusted_rand_score(model.labels_, groups_of(all_frames[-1])) == 1


def test_spectral_groups_are_those_of_scikit_learn():
    s, all_frames = frames("nearness", "spectral", kind="moons", groups=2)
    x, _ = nearness._cloud(s)
    far = nearness._far(x, x)
    near = far <= np.sort(far, axis=1)[:, [s.neighbours]]
    net = (near | near.T) & ~np.eye(len(x), dtype=bool)
    model = SpectralClustering(2, affinity="precomputed", random_state=0).fit(net * 1.0)
    assert adjusted_rand_score(model.labels_, groups_of(all_frames[-1])) > 0.95


def test_the_silhouette_is_that_of_scikit_learn():
    rng = np.random.default_rng(1)
    x, labels = rng.normal(size=(50, 2)), rng.integers(0, 4, 50)
    assert nearness.silhouette(x, labels) == pytest.approx(silhouette_score(x, labels))


def test_pca_shows_as_much_as_in_scikit_learn():
    s, all_frames = frames("dimensions", "pca")
    x, _ = dimensions.make(s)
    share = PCA(2).fit(x).explained_variance_ratio_.sum()
    marks = [frame.marks["variance explained, in %"] for frame in all_frames]
    assert marks[-1] == pytest.approx(100 * share, abs=1e-4)
    assert np.all(np.diff(marks) > -1e-9)


def test_the_chances_of_t_sne_are_those_of_scikit_learn():
    x, _ = dimensions.make(settings("dimensions", "tsne"))
    p = dimensions.closeness(x, 20)
    reference = _joint_probabilities(dimensions.squares(x), 20, 0)
    assert p[np.triu_indices(len(x), 1)] == pytest.approx(reference, abs=1e-7)


def test_the_ties_of_umap_add_up_and_its_curve_fits():
    x, _ = dimensions.make(settings("dimensions", "umap"))
    tied = dimensions.ties(x, 12)
    assert np.allclose(tied, tied.T) and tied.max() <= 1 and np.all(np.diag(tied) == 0)
    # Every point is tied to its nearest one without a doubt.
    assert np.all(tied.max(axis=1) > 1 - 1e-9)
    # umap-learn finds these two numbers for a least distance of 0.1.
    assert dimensions.fall(0.1) == pytest.approx((1.577, 0.895), abs=0.01)


def test_the_slopes_of_the_autoencoder_are_right():
    rng = np.random.default_rng(0)
    x, net = rng.normal(size=(7, 4)), dimensions.Net((4, 5, 2, 5, 4), rng)
    _, _, slopes = net.look(x)
    for layer, slope in zip(net.layers, slopes, strict=True):
        for part, exact in zip(layer, slope, strict=True):
            for at in np.ndindex(part.shape):
                kept, losses = part[at], []
                for side in (1e-5, -1e-5):
                    part[at] = kept + side
                    losses.append(net.look(x)[0])
                part[at] = kept
                assert (losses[0] - losses[1]) / 2e-5 == pytest.approx(exact[at], abs=1e-7)


def test_what_the_examples_of_the_dimensions_say():
    def kept(example):
        _, all_frames = frames("dimensions", example.method, **example.settings)
        return [frame.marks for frame in all_frames]

    sheet, flat, _, crumbs, bent = (kept(one) for one in LABS["dimensions"].examples)
    share = "neighbours kept, in %"
    assert sheet[-1][share] > flat[-1][share] + 10
    usual = frames("dimensions", "tsne")[1][-1].marks[share]
    assert crumbs[-1][share] < usual - 5
    lost = [one["reconstruction error"] for one in bent]
    assert (
        lost[0]["this network"] > lost[0]["PCA with two components"] > 2 * lost[-1]["this network"]
    )


def test_what_the_examples_of_the_groups_say():
    _, joined = frames("nearness", "joining", groups=1)
    heights = [frame.marks["distance of the merge"] for frame in joined]
    assert heights[-1] > 5 * heights[-4]
    for method in ({"method": "spectral"}, {"method": "joining", "link": "single"}):
        s, all_frames = frames("nearness", kind="moons", noise=0.04, groups=2, **method)
        cloud = nearness.make_cloud(
            nearness.Recipe(kind="moons", rows=s.rows, noise=s.noise, seed=s.data_seed)
        )
        assert adjusted_rand_score(cloud.made, groups_of(all_frames[-1])) > 0.95
    found = [int(frames("nearness", "uphill", width=w)[1][-1].scores[0][0]) for w in (0.1, 0.3)]
    assert found[0] > found[1] == 3


def test_what_the_examples_of_the_curves_say():
    def count(example):
        return frames("curves", example.method, **example.settings)[1]

    sure, short, single, tube, _ = (count(one) for one in LABS["curves"].examples[:5])
    band = "width of the band"
    assert sure[-1].marks[band] < sure[0].marks[band] / 3
    assert short[-1].marks[band] > 2 * sure[-1].marks[band]
    zeros = [sum(w != 0 for w in frame.marks["weights"].values()) for frame in single]
    assert zeros[0] == 0 and 1 in zeros and zeros[-1] >= 5
    assert int(tube[-1].scores[1][0]) < 15
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        frames("curves", "gp", added=[[0.4, 1.0]])
