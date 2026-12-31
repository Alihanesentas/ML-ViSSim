"""Well-known models from scikit-learn, for a model of one's own to be compared with.

They are imported only when one of them is asked for, because without a server scikit-learn is a
large download.
"""

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

# More columns than this make too many products for a polynomial.
MOST_FOR_PRODUCTS = 12


@dataclass(frozen=True)
class Ready:
    """`make` gets whether there are two classes, the seed, and one of `values` as its settings.

    The first of `values` is what scikit-learn takes by itself, or what is usual.
    """

    label: str
    make: Callable
    values: tuple[dict, ...] = ({},)
    classes: str = ""  # what it is called for two classes, if that is something else
    only: str = ""  # "numbers" or "classes" for a model that can do only one of them
    grid: Callable | None = field(default=None)  # the values, if they depend on the columns

    def values_for(self, columns: int) -> tuple[dict, ...]:
        return self.grid(columns) if self.grid else self.values


def _guess(classes, seed):
    from sklearn.dummy import DummyClassifier, DummyRegressor

    return DummyClassifier(strategy="most_frequent") if classes else DummyRegressor()


def _linear(classes, seed, **given):
    from sklearn.linear_model import LinearRegression, LogisticRegression

    return LogisticRegression(max_iter=1000, **given) if classes else LinearRegression()


def _ridge(classes, seed, **given):
    from sklearn.linear_model import Ridge

    return Ridge(**given)


def _polynomial(classes, seed, degree, alpha=1e-3):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    products = PolynomialFeatures(degree, include_bias=False)
    return make_pipeline(products, StandardScaler(), Ridge(alpha))


def _neighbours(classes, seed, **given):
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

    return (KNeighborsClassifier if classes else KNeighborsRegressor)(**given)


def _tree(classes, seed, **given):
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    return (DecisionTreeClassifier if classes else DecisionTreeRegressor)(
        random_state=seed, **given
    )


def _forest(classes, seed, **given):
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

    return (RandomForestClassifier if classes else RandomForestRegressor)(
        n_estimators=100, random_state=seed, **given
    )


def _boosting(classes, seed, **given):
    from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor

    return (GradientBoostingClassifier if classes else GradientBoostingRegressor)(
        random_state=seed, **given
    )


def _vectors(classes, seed, **given):
    from sklearn.svm import SVC, SVR

    return (SVC if classes else SVR)(**given)


def _network(classes, seed, **given):
    from sklearn.neural_network import MLPClassifier, MLPRegressor

    usual = {"hidden_layer_sizes": (32, 32), "solver": "lbfgs", "max_iter": 200}
    return (MLPClassifier if classes else MLPRegressor)(random_state=seed, **(usual | given))


def _degrees(columns: int) -> tuple[dict, ...]:
    if columns == 1:
        return tuple({"degree": d} for d in (3, 2, 5, 8))
    return tuple({"degree": 2, "alpha": a} for a in (1e-3, 1, 10, 100))


READY = {
    "guess": Ready("Mean (baseline)", _guess, classes="Majority class (baseline)"),
    "linear": Ready("Linear regression", _linear, classes="Logistic regression"),
    "ridge": Ready(
        "Ridge regression",
        _ridge,
        tuple({"alpha": a} for a in (1, 0.1, 10, 100)),
        only="numbers",
    ),
    "polynomial": Ready("Polynomial", _polynomial, only="numbers", grid=_degrees),
    "neighbours": Ready(
        "k-nearest neighbours", _neighbours, tuple({"n_neighbors": k} for k in (5, 3, 10, 20))
    ),
    "tree": Ready("Decision tree", _tree, tuple({"max_depth": d} for d in (None, 2, 4, 8))),
    "forest": Ready(
        "Random forest", _forest, tuple({"min_samples_leaf": least} for least in (1, 3, 8))
    ),
    "boosting": Ready(
        "Gradient boosting",
        _boosting,
        (
            {"max_depth": 3, "n_estimators": 100},
            {"max_depth": 1, "n_estimators": 100},
            {"max_depth": 2, "n_estimators": 100},
            {"max_depth": 2, "n_estimators": 300},
        ),
    ),
    "vectors": Ready(
        "Support vector machine",
        _vectors,
        tuple({"C": c, "gamma": g} for g in ("scale", 1.0) for c in (1, 10, 100)),
    ),
    "network": Ready(
        "Neural network, 32 + 32", _network, tuple({"alpha": a} for a in (1e-4, 1e-1, 3))
    ),
}


def fitting(name: str, columns: int, classes: bool) -> bool:
    """Whether this model makes sense for such a table."""
    if READY[name].only == ("numbers" if classes else "classes"):
        return False
    return name != "polynomial" or columns <= MOST_FOR_PRODUCTS


def label_of(name: str, classes: bool) -> str:
    return (classes and READY[name].classes) or READY[name].label


def fitted(name, given, classes, seed, x, y):
    if name == "neighbours":
        given = {"n_neighbors": min(given["n_neighbors"], len(x))}
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        # One that stops before it has fully arrived is still a model, and is judged as it is.
        warnings.simplefilter("ignore")
        return READY[name].make(classes, seed, **given).fit(x, y)


def predicted(name, given, classes, seed, x, y, places) -> np.ndarray:
    """Learns from x and y, and says what it expects at other places."""
    return np.asarray(fitted(name, given, classes, seed, x, y).predict(places), dtype=float)


# How deep a tree is shown at most while it grows, and at how many steps a network.
DEEPEST = 20
LOOKS = (1, 2, 3, 5, 8, 12, 18, 25, 35, 50, 70, 100, 140, 200)


def stages(name, given, classes, seed, x, y, places) -> tuple[str, list[tuple[int, np.ndarray]]]:
    """What a model says at some places while it learns: the word for a step, and the steps.

    A model that is solved at once has one step alone. The last step is the model of `predicted`.
    """
    if name == "tree":
        # A tree of a smaller depth is the upper part of a deeper one.
        whole = fitted(name, given, classes, seed, x, y)
        depths = range(min(whole.get_depth(), DEEPEST) + 1)
        found = [
            (d, predicted(name, {"max_depth": d}, classes, seed, x, y, places)) for d in depths if d
        ]
        return "depth", [*found[:-1], (whole.get_depth(), whole.predict(places).astype(float))]
    if name == "forest":
        trees = fitted(name, given, classes, seed, x, y).estimators_
        # For classes every tree gives a chance, and the forest takes their mean.
        each = [t.predict_proba(places)[:, 1] if classes else t.predict(places) for t in trees]
        means = np.cumsum(each, axis=0) / np.arange(1, len(each) + 1)[:, None]
        return "trees", [
            (k + 1, (one > 0.5).astype(float) if classes else one) for k, one in enumerate(means)
        ]
    if name == "boosting":
        steps = fitted(name, given, classes, seed, x, y).staged_predict(places)
        return "trees", [(k + 1, np.asarray(one, dtype=float)) for k, one in enumerate(steps)]
    if name == "network":
        # The same first weights every time, so a longer training goes on where a short one ended.
        found = []
        for most in LOOKS:
            net = fitted(name, given | {"max_iter": most}, classes, seed, x, y)
            found.append((net.n_iter_, np.asarray(net.predict(places), dtype=float)))
            if net.n_iter_ < most:
                break
        return "steps", found
    return "", [(1, predicted(name, given, classes, seed, x, y, places))]
