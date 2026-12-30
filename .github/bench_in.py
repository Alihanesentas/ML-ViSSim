"""Scratch: runs inside the browser, in Pyodide."""
import json, time
import numpy as np
def timed(f, n=1):
    best = 1e9
    for _ in range(n):
        t = time.perf_counter(); f(); best = min(best, time.perf_counter() - t)
    return round(best, 3)
def formula(n, cols=2):
    return f"h[i] = tanh(sum(j, 1, {cols}, a[i, j]*x[j]) + b[i])\nsum(i, 1, {n}, v[i]*h[i]) + c"
CASES = {"4 weights": ("a * exp(-b * x1) * sin(c * x1 + d)", 2), "33 weights": (formula(8), 2), "61 weights": (formula(15), 2), "117 weights": (formula(29), 2)}
def own():
    from algorithms import ALGORITHMS
    from services.playground import walks
    from services.playground.own_data import make
    from services.playground.own_model import Formulas, OwnModel
    out = []
    for name, (text, cols) in CASES.items():
        for rows in (200, 1000, 5000):
            seen, new = make("sin(x1) * cos(x2)", cols, rows, 0.1, 0, 3, 0)
            t = time.perf_counter(); forms = Formulas(text, "(p - y)^2 / 2", ("x1", "x2")); read = round(time.perf_counter() - t, 3)
            model = OwnModel(forms, forms.weights, {}); start = np.random.default_rng(0).uniform(-1, 1, len(forms.weights))
            work = 300 * (rows + 500) * forms.work
            row = [name, rows, len(forms.weights), forms.work, f"{work:.1e}", work <= walks.MOST_WORK, read]
            for kind, given, steps in (("Adam", {"learning_rate": 0.02}, 100), ("LBFGS", {}, 100)):
                alg = lambda: ALGORITHMS.get(kind)(given)
                slow = timed(lambda: walks.walk(model, seen, new, alg(), start, steps)) if rows < 5000 or len(start) < 70 else None
                row += [kind, slow, timed(lambda: walks.arrive(model, seen, alg(), start, steps, 0, None))]
            out.append(row)
    return out
def ready():
    t = time.perf_counter()
    import sklearn.ensemble, sklearn.linear_model, sklearn.neighbors, sklearn.neural_network, sklearn.svm, sklearn.tree
    from model_lab import ready as make
    out = [["import", round(time.perf_counter() - t, 2)]]
    rng = np.random.default_rng(0)
    for rows in (200, 1000, 5000):
        x = rng.normal(size=(rows, 10)); y = x[:, 0] * x[:, 1] + np.sin(2 * x[:, 2]) + 0.3 * rng.normal(size=rows)
        for kind in ("linear", "near", "tree", "forest", "boost", "vector", "network"):
            if rows == 5000 and kind == "network": continue
            m = make(kind)(0); out.append([kind, rows, timed(lambda: m.fit(x, y).predict(x[: rows // 5]))])
    return out
def whole():
    """Two of the 20 splits of the picture with 442 rows, in the browser."""
    import sklearn.datasets
    from model_lab import Own, one_split, splits
    from services.playground.own_data import Rows
    d = sklearn.datasets.load_diabetes(scaled=False); names = tuple(d.feature_names)
    rows = Rows({n: d.data[:, k] for k, n in enumerate(names)}, d.target); out = []
    own = Own("Your model", "w0 + w1*bmi + w2*bp + w3*s5 + w4*sex + w5*s3 + w6*bmi*bp", "(p - y)^2 / 2", dict.fromkeys([f"w{k}" for k in range(7)], 0.0), names, "LBFGS", {}, 60, 1)
    kinds = ["guess", "linear", "ridge", "near", "tree", "forest", "boost", "vector", "network"]
    for tune in (False, True):
        t = time.perf_counter(); found = [one_split((rows, [own, *kinds], cut, s, 0, True, tune, False)) for s, cut in enumerate(splits(rows.y, 5, 4, 0)[:3])]
        out.append(["tuned" if tune else "usual", "20 splits take", round((time.perf_counter() - t) / 3 * 20, 1), [round(f[0], 2) for f in found[0]]])
    return out
