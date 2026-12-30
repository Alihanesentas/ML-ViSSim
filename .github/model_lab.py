"""Scratch: a fair test of a typed-in model against ready ones. Not for main yet."""

import time

import numpy as np
from scipy import stats

from algorithms import ALGORITHMS
from services.playground import walks
from services.playground.own_data import Rows
from services.playground.own_model import Formulas, OwnModel


def splits(y, folds, repeats, seed, classes=False, ordered=False):
    """The same for every model: `repeats` times all rows, cut into `folds` parts by chance."""
    count, found = len(y), []
    if ordered:
        ends = np.linspace(count // 2, count, folds + 1).round().astype(int)
        return [(np.arange(a), np.arange(a, b)) for a, b in zip(ends, ends[1:], strict=False)]
    for k in range(repeats):
        order = np.random.default_rng([seed, k]).permutation(count)
        if classes:
            order = order[np.argsort(y[order], kind="stable")]
        part = np.empty(count, dtype=int)
        part[order] = np.arange(count) % folds
        found += [(np.flatnonzero(part != f), np.flatnonzero(part == f)) for f in range(folds)]
    return found


def table_of(rows, names):
    return np.column_stack([rows.columns[n] for n in names])


def scaled(rows, seen, new):
    shift = {n: x[seen].mean() for n, x in rows.columns.items()}
    size = {n: x[seen].std() or 1 for n, x in rows.columns.items()}
    columns = {n: (x - shift[n]) / size[n] for n, x in rows.columns.items()}
    whole = Rows(columns, rows.y)
    return whole.take(seen), whole.take(new)


class Own:
    def __init__(self, label, formula, loss, start, names, algorithm="LBFGS", settings=None, steps=300, starts=1, spread=2.0):
        self.label, self.names = label, names
        self.formulas = Formulas(formula, loss, names)
        self.model = OwnModel(self.formulas, self.formulas.weights, {})
        self.start = np.array([start[n] for n in self.formulas.weights], dtype=float)
        self.algorithm, self.settings, self.steps = algorithm, settings or {}, steps
        self.starts, self.spread = starts, spread

    @property
    def size(self):
        return len(self.formulas.weights)

    def begin(self, seed):
        """0 is the start that was typed in, all others are drawn by chance."""
        if not seed:
            return self.start
        return np.random.default_rng([77, seed]).uniform(-self.spread, self.spread, self.size)

    def fit(self, seen, begin):
        w = walks.arrive(self.model, seen, ALGORITHMS.get(self.algorithm)(self.settings), begin, self.steps, 0, None)
        return w if w is not None else begin

    def learn(self, seen, split):
        """The lowest cost on the rows to learn from decides between starts, never the held-back rows."""
        ends = [self.fit(seen, self.begin(0 if k == 0 else 1000 * (split + 1) + k)) for k in range(self.starts)]
        costs = [self.model.calculate_cost(seen, w) for w in ends]
        return ends[int(np.nanargmin(costs))]


def ready(kind, classes=False):
    from sklearn.dummy import DummyClassifier, DummyRegressor
    from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
    from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures
    from sklearn.svm import SVC, SVR
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    c = classes
    return {
        "guess": lambda s, **k: (DummyClassifier(strategy="prior") if c else DummyRegressor()),
        "linear": lambda s, **k: LogisticRegression(max_iter=1000) if c else LinearRegression(),
        "ridge": lambda s, **k: Ridge(**k),
        "poly": lambda s, degree=5: make_pipeline(PolynomialFeatures(degree), Ridge(1e-3)),
        "near": lambda s, **k: (KNeighborsClassifier if c else KNeighborsRegressor)(**({"n_neighbors": 5} | k)),
        "tree": lambda s, **k: (DecisionTreeClassifier if c else DecisionTreeRegressor)(random_state=s, **k),
        "forest": lambda s, **k: (RandomForestClassifier if c else RandomForestRegressor)(100, random_state=s, **k),
        "boost": lambda s, **k: (GradientBoostingClassifier if c else GradientBoostingRegressor)(random_state=s, **k),
        "vector": lambda s, **k: (SVC if c else SVR)(**k),
        "network": lambda s, **k: (MLPClassifier if c else MLPRegressor)(**({"hidden_layer_sizes": (32, 32), "solver": "lbfgs", "max_iter": 200} | k), random_state=s),
    }[kind]


LABELS = {"guess": "Always the mean", "linear": "Linear regression", "ridge": "Ridge regression", "poly": "Polynomial, degree 5", "near": "Nearest neighbours",
          "tree": "Decision tree", "forest": "Random forest", "boost": "Gradient boosting", "vector": "Support vector machine", "network": "Neural network, 32 + 32"}
TUNED = {"ridge": [{"alpha": a} for a in (0.1, 1, 10, 100)], "near": [{"n_neighbors": k} for k in (3, 5, 10, 20)], "tree": [{"max_depth": d} for d in (2, 4, 8, None)],
         "forest": [{"min_samples_leaf": m} for m in (1, 3, 8)], "boost": [{"max_depth": d, "n_estimators": n} for d, n in ((1, 100), (2, 100), (3, 100), (2, 300))],
         "vector": [{"C": c, "gamma": g} for c in (1, 10, 100) for g in ("scale", 1.0)], "network": [{"alpha": a} for a in (1e-4, 1e-1, 3)]}


def error(p, y, classes):
    return float((((p > 0.5) if classes else p) != y).mean()) if classes else float(np.sqrt(np.mean((p - y) ** 2)))


def one_split(job):
    """Every model on one split. The scale of the columns and of y comes from the rows to learn from alone."""
    rows, entries, (seen, new), s, seed, scale, tune, classes = job
    names = tuple(rows.columns)
    a, b = scaled(rows, seen, new) if scale else (rows.take(seen), rows.take(new))
    xa, xb = table_of(a, names), table_of(b, names)
    shift, size = (0, 1) if classes else (a.y.mean(), a.y.std() or 1)
    found = []
    for one in entries:
        began = time.perf_counter()
        if isinstance(one, Own):
            p = one.model.predict(b, one.learn(a, s))
        else:
            extra, y = {}, (a.y - shift) / size
            if tune and one in TUNED:
                (i, j), best = splits(a.y, 4, 1, seed + 1, classes)[0], np.inf
                for given in TUNED[one]:
                    e = error(ready(one, classes)(s, **given).fit(xa[i], y[i]).predict(xa[j]), y[j], classes)
                    if e < best:
                        best, extra = e, given
            p = ready(one, classes)(s, **extra).fit(xa, y).predict(xb) * size + shift
        found.append((error(p, b.y, classes), p - b.y, time.perf_counter() - began))
    return found


def fair_test(rows, owns, kinds, folds=5, repeats=4, seed=0, scale=True, tune=False, classes=False):
    import multiprocessing

    cuts, entries = splits(rows.y, folds, repeats, seed, classes), [*owns, *kinds]
    jobs = [(rows, entries, cut, s, seed, scale, tune, classes) for s, cut in enumerate(cuts)]
    with multiprocessing.Pool(4) as pool:
        told = pool.map(one_split, jobs, chunksize=1)
    out = np.array([[one[0] for one in split] for split in told]).T
    spent = np.array([[one[2] for one in split] for split in told]).sum(axis=0)
    off = np.zeros((len(entries), rows.size))
    for split, (_seen, new) in zip(told, cuts, strict=True):
        for e, one in enumerate(split):
            off[e, new] += one[1] / repeats
    share = len(cuts[0][1]) / len(cuts[0][0])
    return {"labels": [one.label if isinstance(one, Own) else LABELS[one] for one in entries], "errors": out.tolist(), "seconds": spent.tolist(), "off": off.tolist(), "against": [against(out[0], one, share, len(entries) - 1) for one in out], "rows": [len(cuts[0][0]), len(cuts[0][1])]}


def against(own, other, share, rivals):
    """How much higher the error of the other one is, with an interval for repeated splits (Nadeau and Bengio 2003).

    The splits share rows, so the plain interval would be far too narrow. With several rivals each gets its part of the 5 %.
    """
    d = other - own
    if not d.any():
        return None
    wide = np.sqrt(d.var(ddof=1) * (1 / len(d) + share)) * stats.t.ppf(1 - 0.05 / rivals / 2, len(d) - 1)
    naive = np.sqrt(d.var(ddof=1) / len(d)) * stats.t.ppf(0.975, len(d) - 1)
    return {"mean": float(d.mean()), "low": float(d.mean() - wide), "high": float(d.mean() + wide), "naive": float(naive), "wins": int((d > 0).sum())}
