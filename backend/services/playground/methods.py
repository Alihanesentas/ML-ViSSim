"""Well-known methods on a whole table, however many columns it has.

Each of them says after every step what it says of the rows, and what the answer for one row is made
of: parts that add up to it, so that nobody has to believe a method that is a closed box.
"""

import numpy as np

from core.errors import InvalidInput
from labs.nearness import merges
from labs.unusual import distance, neighbours, outlier_factor, usual_depth
from services.clusters import cluster_steps
from services.playground import views
from services.playground.fair_test import two_classes
from services.playground.own_data import Rows
from services.playground.ready_models import LOOKS, READY, fitted, fitting

# A picture has no more rows than the map, no more places along a column, and no more steps.
MOST, LINE, FRAMES = views.MOST_MAPPED, 81, 40
# These are at their best only if y is neither tiny nor huge.
PLAIN_Y = ("guess", "linear", "neighbours", "tree", "forest", "boosting")


def few(count: int, most: int = FRAMES) -> list[int]:
    """Which of `count` steps are shown: closer together at the beginning, and always the last."""
    if count <= most:
        return list(range(count))
    return sorted({int(round((count - 1) * (k / (most - 1)) ** 2)) for k in range(most)})


def plain(values) -> list:
    """Numbers short enough to send thousands of them."""
    return [float(f"{v:.5g}") for v in np.asarray(values, dtype=float)]


def one(text: str, numbers: str, value: float) -> dict:
    return {"text": text, "numbers": numbers, "value": float(value) if abs(value) > 1e-12 else 0.0}


def short(v: float) -> str:
    return f"{v:.3g}".replace("-", "−")


# ---- Models that learn y


def ready(name: str, seen: Rows, new: Rows, held: dict[str, float]) -> dict:
    """What a model says along every column, for the rows, and why it says so at one place."""
    classes, names = two_classes(seen.y), list(seen.columns)
    if not fitting(name, len(names), classes):
        raise InvalidInput("This model does not fit such a table. Choose another one.")
    raw = np.column_stack([*seen.columns.values()])
    middle, wide = raw.mean(axis=0), raw.std(axis=0)
    wide = np.where(wide > 0, wide, 1)
    x, at = (raw - middle) / wide, np.array([held[n] for n in names])
    lines = {n: np.linspace(raw[:, j].min(), raw[:, j].max(), LINE) for j, n in enumerate(names)}
    along = np.repeat(at[None], LINE * len(names), axis=0)
    for j, n in enumerate(names):
        along[j * LINE : (j + 1) * LINE, j] = lines[n]
    others = [rows[:MOST] for rows in (raw, np.column_stack([*new.columns.values()]))]
    places = (np.concatenate([along, at[None], *others]) - middle) / wide
    shift, size = (0, 1) if classes or name in PLAIN_Y else (seen.y.mean(), seen.y.std() or 1)
    y, given = (seen.y - shift) / size, READY[name].values_for(len(names))[0]
    word, found = _learning(name, given, classes, x, y, places, places[len(along)], names)
    shown = [found[k] for k in few(len(found))]
    ends = np.cumsum([len(along), 1, len(others[0])])
    told = []
    for k, said, why in shown:
        a, here, b, c = np.split(np.asarray(said, dtype=float) * size + shift, ends)
        if name not in PLAIN_Y and not classes:
            why = [*why, _back(why[-1]["total"], shift, size)]
        told.append(
            {
                "step": int(k),
                "lines": {
                    n: plain(part) for n, part in zip(names, a.reshape(-1, LINE), strict=True)
                },
                "here": float(here[0]),
                "seen": plain(b),
                "new": plain(c),
                "why": why,
            }
        )
    return {
        "word": word,
        "classes": classes,
        "places": {n: plain(v) for n, v in lines.items()},
        "steps": told,
    }


def _back(z: float, shift: float, size: float) -> dict:
    rows = [
        one("mean of y", "", shift),
        one("the sum above", f"{short(size)} × {short(z)}", size * z),
    ]
    return {"lead": "Back in the unit of y", "rows": rows, "total": float(shift + size * z)}


def _chance(z: float) -> dict:
    p = float(1 / (1 + np.exp(-z)))
    return {"lead": "As a chance of 1: 1 / (1 + e^−sum)", "rows": [], "total": p}


def _learning(name, given, classes, x, y, places, at, names):
    """The word for a step, and for every step: its number, what the model says, and why."""

    def said(model, where=places):
        if classes and hasattr(model, "predict_proba"):
            return model.predict_proba(where)[:, 1]
        return np.asarray(model.predict(where), dtype=float)

    model = fitted(name, given, classes, 0, x, y)
    if name == "tree":
        found = []
        for depth in range(1, model.get_depth() + 1):
            part = fitted(name, {"max_depth": depth}, classes, 0, x, y)
            found.append((depth, said(part), [_way(part.tree_, at, names, classes)]))
        return "depth", found or [(0, said(model), [_way(model.tree_, at, names, classes)])]
    if name == "forest":
        trees = model.estimators_
        each = np.array([said(tree) for tree in trees])
        means = np.cumsum(each, axis=0) / np.arange(1, len(trees) + 1)[:, None]
        starts, shares = zip(
            *(_shares(t.tree_, at, len(names), classes) for t in trees), strict=True
        )
        shares, starts = np.cumsum(shares, axis=0), np.cumsum(starts)
        return "trees", [
            (
                k + 1,
                means[k],
                [
                    _sum(
                        f"What the cuts at each column change, as a mean over {k + 1} trees",
                        [
                            one("all rows", "", starts[k] / (k + 1)),
                            *(
                                one(n, "", v / (k + 1))
                                for n, v in zip(names, shares[k], strict=True)
                            ),
                        ],
                    )
                ],
            )
            for k in range(len(trees))
        ]
    if name == "boosting":
        return "trees", _boosted(model, classes, places, at)
    if name == "network":
        found = []
        for most in LOOKS:
            net = fitted(name, given | {"max_iter": most}, classes, 0, x, y)
            found.append((net.n_iter_, said(net), _neurons(net, at, classes)))
            if net.n_iter_ < most:
                break
        return "steps", found
    return "", [(1, said(model), _parts(name, model, classes, x, y, at, names))]


def _sum(lead: str, rows: list[dict]) -> dict:
    return {"lead": lead, "rows": rows, "total": float(sum(row["value"] for row in rows))}


def _at_nodes(tree, classes) -> np.ndarray:
    """What every node of a tree would answer."""
    values = tree.value[:, 0]
    return values[:, 1] / values.sum(axis=1) if classes else values[:, 0]


def _walk(tree, at):
    """The nodes that a place comes through, from the root to its leaf."""
    node, found = 0, [0]
    while tree.children_left[node] >= 0:
        left = np.float32(at[tree.feature[node]]) <= tree.threshold[node]
        node = int((tree.children_left if left else tree.children_right)[node])
        found.append(node)
    return found


def _way(tree, at, names, classes) -> dict:
    says, way = _at_nodes(tree, classes), _walk(tree, at)
    rows = [one("all rows", f"{tree.n_node_samples[0]} rows", says[0])]
    for before, after in zip(way, way[1:], strict=False):
        left = after == tree.children_left[before]
        text = f"{names[tree.feature[before]]} is {'low' if left else 'high'}"
        rows.append(
            one(text, f"{tree.n_node_samples[after]} rows left", says[after] - says[before])
        )
    return _sum(
        "The way through the tree. Every question moves the answer to the mean of what is left",
        rows,
    )


def _shares(tree, at, count, classes) -> tuple[float, np.ndarray]:
    says, way, shares = _at_nodes(tree, classes), _walk(tree, at), np.zeros(count)
    for before, after in zip(way, way[1:], strict=False):
        shares[tree.feature[before]] += says[after] - says[before]
    return float(says[0]), shares


def _boosted(model, classes, places, at) -> list:
    whole = model.staged_predict_proba(places) if classes else model.staged_predict(places)
    stages = [part[:, 1] if classes else part for part in whole]
    rate = model.learning_rate
    leaves = [float(rate * tree.predict(at[None])[0]) for tree in model.estimators_[:, 0]]
    if classes:
        share = model.init_.class_prior_[1]
        start = float(np.log(share / (1 - share)))
    else:
        start = float(np.ravel(model.init_.constant_)[0])
    found = []
    for k, part in enumerate(stages):
        rows = [one("the start", "log of the odds" if classes else "mean of y", start)]
        rows += [
            one(f"tree {i + 1}", f"{rate} × {short(v / rate)}", v)
            for i, v in enumerate(leaves[: k + 1])
        ]
        why = [_sum("Every tree corrects what the ones before have left over", rows)]
        found.append((k + 1, part, why + ([_chance(why[0]["total"])] if classes else [])))
    return found


def _neurons(net, at, classes) -> list[dict]:
    here = at
    for w, b in zip(net.coefs_[:-1], net.intercepts_[:-1], strict=True):
        here = np.maximum(here @ w + b, 0)
    last = net.coefs_[-1][:, 0]
    rows = [
        one(f"neuron {i + 1}", f"{short(w)} × {short(h)}", w * h)
        for i, (w, h) in enumerate(zip(last, here, strict=True))
        if h
    ]
    why = [
        _sum(
            "The last layer adds up its neurons. One that is silent adds nothing",
            [*rows, one("its own weight", "", net.intercepts_[-1][0])],
        )
    ]
    return why + ([_chance(why[0]["total"])] if classes else [])


def _parts(name, model, classes, x, y, at, names) -> list[dict]:
    """The sum behind an answer that is there at once."""
    if name == "guess":
        return [
            _sum(
                "It never looks at the columns",
                [one("larger class" if classes else "mean of y", "", model.predict(at[None])[0])],
            )
        ]
    if name == "neighbours":
        far, who = model.kneighbors(at[None])
        count = len(who[0])
        rows = [
            one(f"row {i + 1}", f"{short(y[i])} / {count}, {short(d)} away", y[i] / count)
            for d, i in zip(far[0], who[0], strict=True)
        ]
        return [
            _sum(
                f"The mean of the {count} nearest rows. Distances count in standard deviations",
                rows,
            )
        ]
    if name == "vectors":
        spread = float(model._gamma)
        likes = np.exp(-spread * ((model.support_vectors_ - at) ** 2).sum(axis=1))
        rows = [
            one(f"row {i + 1}", f"{short(a)} × {short(k)}", a * k)
            for i, a, k in zip(model.support_, model.dual_coef_[0], likes, strict=True)
        ]
        why = _sum(
            "Rows that lie near count most: a weight of its own times how near each is",
            [*rows, one("b", "", model.intercept_[0])],
        )
        return (
            [why, {"lead": "Above 0 it says 1", "rows": [], "total": float(why["total"] > 0)}]
            if classes
            else [why]
        )
    if name == "polynomial":
        products, even, last = (step for _name, step in model.steps)
        told = even.transform(products.transform(at[None]))[0]
        of = [n.replace(" ", " · ") for n in products.get_feature_names_out(names)]
        coefficients, intercept = last.coef_, last.intercept_
    else:
        told, of = at, names
        coefficients, intercept = np.ravel(model.coef_), float(np.ravel(model.intercept_)[0])
    rows = [
        one(n, f"{short(w)} × {short(v)}", w * v)
        for n, w, v in zip(of, coefficients, told, strict=True)
    ]
    why = _sum(
        "A weight times its column, counted in standard deviations from the mean",
        [one("everywhere", "", intercept), *rows],
    )
    return [why, _chance(why["total"])] if classes else [why]


# ---- Rows that do not belong

ODD = {"forest": "Isolation forest", "local": "Local outlier factor", "gaussian": "One Gaussian"}
TREES, SAMPLE, NEAR, TRUSTED = 100, 256, 20, 0.75


def _depths(sample, places, rng, most) -> np.ndarray:
    """How many cuts by chance it takes in one tree until each place is alone."""
    depth, waiting = np.zeros(len(places)), [(sample, np.arange(len(places)), 0)]
    while waiting:
        rows, here, level = waiting.pop()
        wide = np.ptp(rows, axis=0) if len(rows) else np.zeros(places.shape[1])
        if level >= most or len(rows) <= 1 or not wide.any():
            depth[here] = level + usual_depth(len(rows))
            continue
        axis = int(rng.choice(np.flatnonzero(wide)))
        at = rng.uniform(rows[:, axis].min(), rows[:, axis].max())
        left, right = rows[:, axis] < at, places[here, axis] < at
        waiting += [(rows[left], here[right], level + 1), (rows[~left], here[~right], level + 1)]
    return depth


def odd(kind: str, rows: Rows) -> dict:
    """How strange every row is, step by step, and the numbers this comes from."""
    x = views.even(rows.columns)
    if len(x) < 10:
        raise InvalidInput("With fewer than 10 rows nobody can say what is usual")
    if kind == "forest":
        rng, size = np.random.default_rng(0), min(SAMPLE, len(x))
        most, total = max(1, int(np.ceil(np.log2(size)))), np.zeros(min(len(x), MOST))
        shown, steps = {*few(TREES)}, []
        for tree in range(TREES):
            total += _depths(x[rng.choice(len(x), size, replace=False)], x[:MOST], rng, most)
            if tree in shown:
                mean = total / (tree + 1)
                steps.append(
                    {
                        "step": tree + 1,
                        "strange": plain(2 ** (-mean / usual_depth(size))),
                        "own": plain(mean),
                    }
                )
        return {"word": "trees", "usual": usual_depth(size), "steps": steps}
    if kind == "local":
        x = x[:MOST]
        most = min(NEAR, len(x) - 1)
        near, steps = neighbours(x, x[:1], most), []
        for k in range(1, most + 1):
            strange, _ = outlier_factor(*near, k)
            steps.append({"step": k, "strange": plain(strange), "own": plain(near[0][0][:, k - 1])})
        return {"word": "neighbours", "nearest": near[0][1].tolist(), "steps": steps}
    kept, trusted, steps = (
        max(x.shape[1] + 1, int(np.ceil(TRUSTED * len(x)))),
        np.ones(len(x), bool),
        [],
    )
    for step in range(30):
        middle = x[trusted].mean(axis=0)
        spread = np.cov(x[trusted].T, bias=True).reshape(x.shape[1], -1) + 1e-9 * np.eye(x.shape[1])
        strange = distance(x, middle, spread)
        steps.append(
            {"step": step, "strange": plain(np.sqrt(strange[:MOST])), "own": plain(strange[:MOST])}
        )
        before, trusted = trusted, np.zeros(len(x), bool)
        trusted[np.argsort(strange, kind="stable")[:kept]] = True
        if step and (trusted == before).all():
            break
    away = x[:MOST] - middle
    parts = away * (away @ np.linalg.inv(spread))
    return {"word": "rounds", "trusted": kept, "steps": steps, "parts": [plain(p) for p in parts]}


# ---- Groups

GROUPS = {
    "means": "k-means",
    "mixture": "Mixture of Gaussians",
    "density": "DBSCAN",
    "joining": "Joining the nearest",
}
NARROW, ENOUGH = 0.05, 5


def groups(kind: str, rows: Rows, count: int) -> dict:
    """The groups after every step. A row in none has the group -1."""
    if kind == "means":
        return views.groups(rows, count)
    x = views.even(rows.columns)
    if kind == "mixture":
        return _mixture(x, count)
    x = x[:MOST]
    far = np.sqrt(cluster_steps.squares_to(x, x))
    if kind == "density":
        # The distance at which nine of ten rows have enough others around them.
        enough = min(ENOUGH, len(x))
        near = float(np.quantile(np.sort(far, axis=1)[:, enough - 1], 0.9))
        end, counts, events = cluster_steps.density_groups(x, near, enough)
        steps, labels, shown = [], np.full(len(x), -1), {*few(len(events))}
        for k, (row, _by, group, _what) in enumerate(events):
            labels[row] = group
            if k in shown:
                steps.append(labels.tolist())
        steps[-1] = end.tolist()
        return {"labels": steps, "near": near, "enough": enough, "around": counts.tolist()}
    labels, joined = np.arange(len(x)), list(merges(x, "ward"))
    steps, gaps, last = [], [], len(x) - min(count, len(x))
    for k in range(last + 1):
        if k > last - FRAMES:
            # The largest group has the first colour.
            _, where, sizes = np.unique(labels, return_inverse=True, return_counts=True)
            steps.append(
                np.argsort(np.argsort(-sizes, kind="stable"), kind="stable")[where].tolist()
            )
            gaps.append(joined[k - 1][2] if k else 0.0)
        if k < last:
            labels[labels == joined[k][1]] = joined[k][0]
    following = [gap for _a, _b, gap in joined[last : last + 3]]
    return {"labels": steps, "gaps": plain(gaps), "next": plain(following), "left": len(x) - last}


def _mixture(x: np.ndarray, count: int) -> dict:
    """EM for groups that are ellipses in all columns at once."""
    n, d = x.shape
    centres = cluster_steps.first_centres(x, min(count, n), "spread", 0)
    shares = np.full(len(centres), 1 / len(centres))
    spreads = np.repeat(np.eye(d)[None], len(centres), axis=0)
    told, before = [], -np.inf
    for _ in range(300):
        logs = np.empty((n, len(centres)))
        for g, (share, centre, spread) in enumerate(zip(shares, centres, spreads, strict=True)):
            _sign, size = np.linalg.slogdet(spread)
            logs[:, g] = np.log(share) - 0.5 * (
                size + d * np.log(2 * np.pi) + distance(x, centre, spread)
            )
        top = logs.max(axis=1, keepdims=True)
        whole = top[:, 0] + np.log(np.exp(logs - top).sum(axis=1))
        parts, score = np.exp(logs - whole[:, None]), float(whole.mean())
        told.append((parts, logs, score))
        if score - before < cluster_steps.SETTLED * 100:
            break
        before, sizes = score, np.maximum(parts.sum(axis=0), 1e-9)
        shares, centres = sizes / sizes.sum(), (parts.T @ x) / sizes[:, None]
        for g in range(len(centres)):
            away = x - centres[g]
            lengths, ways = np.linalg.eigh((parts[:, g, None] * away).T @ away / sizes[g])
            # No group becomes thinner than this, or it could close around a single row.
            spreads[g] = (ways * np.maximum(lengths, NARROW**2)) @ ways.T
    shown = [told[k] for k in few(len(told), 24)]
    return {
        "labels": [parts[:MOST].argmax(axis=1).tolist() for parts, _logs, _score in shown],
        "parts": [[plain(row) for row in parts[:MOST]] for parts, _logs, _score in shown],
        "logs": [[plain(row) for row in logs[:MOST]] for _parts, logs, _score in shown],
        "score": [score for _parts, _logs, score in shown],
    }


# ---- A formula for y

MOST_TERMS, OFFERED, WIDEST = 8, 6, 12
# A plain term is taken instead of a more curious one that explains hardly more.
HARDLY = 0.97


def _offers(columns: dict[str, np.ndarray]) -> dict:
    """Terms that a formula could be put together from, each as something to calculate it with."""
    names, kinds = list(columns), {"{}": lambda x: x, "{}^2": np.square, "{}^3": lambda x: x**3}
    kinds["abs({})"] = np.abs
    waves = {"sin({})": np.sin, "cos({})": np.cos}
    steep = {"exp({})": np.exp, "exp(-{})": lambda x: np.exp(-x)}
    above = {"sqrt({})": np.sqrt, "log({})": np.log, "1/{}": lambda x: 1 / x}
    found = {}
    for name, x in columns.items():
        most, low = np.abs(x).max(), x.min()
        fits = kinds | (waves if most <= 30 else {}) | (steep if most <= 8 else {})
        # A new row can lie below all others, where a root has no value. It counts as the lowest.
        for text, of in (fits | (above if low > 0 else {})).items():
            floor = low if text in above else -np.inf
            found[text.format(name)] = _single(name, of, floor)
    if len(names) <= WIDEST:
        for i, a in enumerate(names):
            found |= {f"{a}*{b}": _product(a, b) for b in names[i + 1 :]}
    return found


def _single(name, of, floor):
    return lambda columns: of(np.maximum(columns[name], floor))


def _product(a, b):
    return lambda columns: columns[a] * columns[b]


def formula(seen: Rows, new: Rows) -> dict:
    """Puts a formula together term by term: always the one that explains most of what is left.

    With so many terms on offer one of them always fits a little by chance. So each new one has to
    pay for its weight and for having been chosen among all of them (the extended Bayesian
    information criterion, Chen and Chen 2008).
    """
    if two_classes(seen.y):
        raise InvalidInput("It looks for a formula of numbers, and y is only 0 or 1 here")
    kinds, n = _offers(seen.columns), seen.size
    offers, fresh = ({text: of(rows.columns) for text, of in kinds.items()} for rows in (seen, new))
    names = [k for k, v in offers.items() if v.std() > 1e-9 * (np.abs(v).max() or 1)]
    ground = np.column_stack([offers[k] - offers[k].mean() for k in names])
    ground = ground / np.linalg.norm(ground, axis=0)
    left, whole = seen.y - seen.y.mean(), float(((seen.y - seen.y.mean()) ** 2).sum())
    others, chosen, steps = ground.copy(), [], []
    least = 1e-12 * max(whole, 1e-300)
    for k in range(min(MOST_TERMS, len(names), n - 2) + 1):
        table = np.column_stack([np.ones(n), *(offers[names[j]] for j in chosen)])
        weights = np.linalg.lstsq(table, seen.y, rcond=None)[0]
        off = float(((seen.y - table @ weights) ** 2).sum())
        says = np.column_stack([np.ones(new.size), *(fresh[names[j]] for j in chosen)]) @ weights
        # How much of all ups and downs of y each term could explain beside the ones that are there.
        gains = (left @ others) ** 2 / max(whole, 1e-300)
        gains[chosen] = 0
        best = np.argsort(-gains, kind="stable")[:OFFERED]
        steps.append(
            {
                "terms": [names[j] for j in chosen],
                "weights": weights.tolist(),
                "seen": 1 - off / whole if whole else 1.0,
                "new": plain(says[:MOST]),
                "price": n * np.log(max(off, least) / n)
                + (k + 1) * np.log(n)
                + 2 * k * np.log(len(names)),
                "offers": [{"text": names[j], "gain": float(gains[j])} for j in best],
            }
        )
        if off <= least or gains[best[0]] <= 1e-12:
            break
        near = [int(j) for j in best if gains[j] >= HARDLY * gains[best[0]]]
        # x is plainer than x^2 or a product, and those are plainer than a root or a wave.
        taken = min(
            near, key=lambda j: ("(" in names[j] or "/" in names[j], names[j] not in seen.columns)
        )
        chosen.append(taken)
        way = others[:, taken] / np.linalg.norm(others[:, taken])
        left = left - way * (way @ left)
        others = others - way[:, None] * (way @ others)
        size = np.linalg.norm(others, axis=0)
        # What is a sum of the terms that are there has nothing new to say.
        others = np.where(size > 1e-6, others / np.maximum(size, 1e-6), 0)
    best = int(np.argmin([one["price"] for one in steps]))
    return {"steps": steps, "best": best, "offered": len(names)}
