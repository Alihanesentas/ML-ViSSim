"""Points that do not belong to the others, found in three ways without being told which ones."""

from functools import partial

import numpy as np

from core.told import about, equation, inside, largest, line, mean_of
from labs.lab import (
    Asked,
    Choice,
    Dial,
    Example,
    Frame,
    Lab,
    Method,
    cells,
    dots,
    lines,
    nearest,
    number,
    of_desk,
    percent,
    shown,
)
from services.data.given import spread

R = 2.0
BOX = (-R, -R, R, R)
SIDE = 48
LINE = (np.arange(SIDE) + 0.5) / SIDE * 2 * R - R
GRID = np.stack([one.ravel() for one in np.meshgrid(LINE, LINE[::-1])], axis=1)
EULER = 0.5772156649015329
MOST_GIVEN = 500  # rows of a table


def make(s):
    """The points, and which of them were thrown in from anywhere. Of a table nobody knows."""
    if of_desk(s):
        x = of_desk(s).plane(1.7)[spread(len(of_desk(s).rows), MOST_GIVEN)]
        return x, np.zeros(len(x), bool)
    rng, count = np.random.default_rng(s.data_seed), s.rows
    side = np.arange(count) % 2
    if s.shape == "clouds":
        x = rng.normal(size=(count, 2)) * np.where(side, 0.09, 0.36)[:, None]
        x += np.where(side[:, None], [1.0, 0.9], [-0.6, -0.4])
    elif s.shape == "ring":
        angle = 2 * np.pi * rng.random(count)
        x = 1.25 * np.column_stack([np.cos(angle), np.sin(angle)])
        x += 0.08 * rng.normal(size=(count, 2))
    else:
        x = rng.normal(size=(count, 2)) @ np.array([[0.7, 0.55], [0, 0.2]])
    odd = rng.uniform(-1.9, 1.9, (s.odd, 2))
    return np.clip(np.concatenate([x, odd]), -1.98, 1.98), np.arange(count + s.odd) >= count


def order(strange, odd) -> float:
    """How often an odd point is stranger than one of the others (the area under the ROC curve)."""
    a, b = strange[odd][:, None], strange[~odd]
    return float(((a > b) + 0.5 * (a == b)).mean())


def _frames(s, x, odd, steps):
    """steps yields: step, how strange every point is, the same for the plane, layers, a sentence, facts."""
    named = max(1, round(s.named * len(x)))
    for step, strange, plane, layers, say, facts, math, ask in steps:
        limit = np.sort(strange)[-named]
        found = strange >= limit
        # Blue is usual, orange is strange, and nothing is where it cannot decide.
        wide = max(np.quantile(np.abs(plane - limit), 0.8), 1e-12)
        right, known = int((found & odd).sum()), bool(odd.any())
        score = order(strange, odd) if known else None
        rows = [f"{k + 1}" for k in np.argsort(-strange)[:5]]
        yield Frame(
            step,
            say,
            [
                cells(np.clip((limit - plane) / wide, -1, 1).reshape(SIDE, SIDE), BOX,
                      smooth=True, alpha=0.4),
                *layers,
                dots(x[~odd], "ink", size=0.8, alpha=0.8),
                dots(x[odd], 1),
                dots(x[found], 4, ring=True),
            ],
            [
                (percent(score), "ROC AUC"),
                (f"{right} of {int(odd.sum())}", "anomalies detected"),
            ] if known else [(str(int(found.sum())), f"of {len(x)} rows flagged")],
            {"ROC AUC": {"this method": score, "random": 0.5}} if known
            else {"score of the most anomalous row": float(strange.max())},
            {"Flagged": f"{int(found.sum())} points", "False positives": str(int((found & ~odd).sum())),
             **facts} if known else {"Highest scores, by row": ", ".join(rows), **_usable(facts)},
            BOX,
            [*math, _sorted(strange, odd, score)] if known else math,
            ask=partial(_met, x, strange, limit, ask),
        )  # fmt: skip


CLOSE = 0.09  # whoever points so near to a point means the point itself


def _met(x, strange, limit, ask, u, v):
    """The score at a place, or of the point there, and whether it would be flagged."""
    i = nearest(x, u, v)
    own = i if np.hypot(*(x[i] - (u, v))) < CLOSE else None
    place = x[i] if own is not None else np.array([u, v])
    what = f"Point {i + 1}" if own is not None else f"Place ({number(u)}, {number(v)})"
    score, math, layers = ask(place, own)
    math.append(
        equation(
            "Flagged if its score reaches the limit, the score of the last flagged point",
            line("g = score - limit", score - limit, score=score, limit=limit),
        )
    )
    return Asked(what, tuple(place), math, [*layers, dots([place], "ink", ring=True, size=1.4)])


def _usable(facts: dict) -> dict:
    """Without known anomalies there is no mean over them."""
    return {name: value for name, value in facts.items() if "anomalies" not in name}


def _sorted(strange, odd, score):
    """The area under the ROC curve as a count of pairs."""
    pairs = int(odd.sum()) * int((~odd).sum())
    lead = "ROC AUC: W pairs of an anomaly and a normal point in which the anomaly has the higher score"
    row = line("U = W/(n_1*n_2)", score, W=score * pairs, n_1=odd.sum(), n_2=(~odd).sum())
    return equation(lead, row)


def usual_depth(count):
    """How many cuts it takes on average until one of `count` points is alone."""
    if count <= 1:
        return 0.0
    if count == 2:
        return 1.0
    return 2 * (np.log(count - 1) + EULER) - 2 * (count - 1) / count


def _tree(sample, places, rng, most, kept=None):
    """Cuts by chance until every point is alone. Gives the depth of all places, and the cuts.

    `kept` is a list that gets every cut and every end: its box, and what stands there."""
    depth, cuts = np.zeros(len(places)), []
    waiting = [(sample, np.arange(len(places)), 0, (-R, -R, R, R))]
    while waiting:
        points, here, level, box = waiting.pop()
        wide = np.ptp(points, axis=0) if len(points) else np.zeros(2)
        if level >= most or len(points) <= 1 or not wide.any():
            depth[here] = level + usual_depth(len(points))
            if kept is not None:
                kept.append((box, level, None, None, len(points)))
            continue
        axis = int(rng.choice(np.flatnonzero(wide)))
        at = rng.uniform(points[:, axis].min(), points[:, axis].max())
        left, right = points[:, axis] < at, places[here, axis] < at
        if kept is not None:
            kept.append((box, level, axis, at, len(points)))
        first, second, ends = list(box), list(box), [[at, at], [box[1 - axis], box[3 - axis]]]
        first[axis + 2] = second[axis] = at
        cuts.append(np.column_stack(ends if axis == 0 else ends[::-1]))
        waiting.append((points[left], here[right], level + 1, tuple(first)))
        waiting.append((points[~left], here[~right], level + 1, tuple(second)))
    return depth, cuts


def forest(s):
    x, odd = make(s)
    rng = np.random.default_rng(s.seed)
    places, size = np.concatenate([x, GRID]), min(s.sample, len(x))
    most = max(1, int(np.ceil(np.log2(size))))

    def steps():
        total, seen, samples = np.zeros(len(places)), shown(s.trees, 60), []
        for tree in range(1, s.trees + 1):
            sample = x[rng.choice(len(x), size, replace=False)]
            tree_cuts = []
            depth, cuts = _tree(sample, places, rng, most, tree_cuts)
            samples.append(tree_cuts)
            total += depth
            if tree not in seen:
                continue
            strange = 2 ** (-total / tree / usual_depth(size))
            yield (
                tree,
                strange[: len(x)],
                strange[len(x) :],
                [lines(cuts, "soft", alpha=0.45, width=1)],
                f"Tree {tree} splits the plane at random (gray). Points that are isolated after few splits are anomalies.",
                {
                    "Mean depth, normal points": f"{(total / tree)[: len(x)][~odd].mean():.1f}",
                    "Mean depth, anomalies": f"{np.mean((total / tree)[: len(x)][odd] if odd.any() else 0):.1f}",
                },
                _isolated(total, tree, size, strange[: len(x)], x),
                partial(_split_off, tuple(samples), size),
            )

    yield from _frames(s, x, odd, steps())


def _depth_in(tree, place):
    """The way of a place down one tree: its cuts, and the end it arrives at."""
    way, box = [], (-R, -R, R, R)
    at = {one[0]: one for one in tree}
    while True:
        _box, level, axis, cut, left = at[box]
        if axis is None:
            return way, level, left
        below = place[axis] < cut
        way.append((axis, cut, below))
        box = list(box)
        box[axis + 2 if below else axis] = cut
        box = tuple(box)


def _split_off(trees, size, place, _own):
    """The isolation score at a place: its depth in every tree, and every tree with its cuts."""
    usual, rows, ways = usual_depth(size), [], []
    for t, tree in enumerate(trees, 1):
        way, level, left = _depth_in(tree, place)
        depth, sign = level + usual_depth(left), ("x_1", "x_2")
        cuts = [
            line(
                f"{sign[axis]} - t_{k}",
                place[axis] - cut,
                **{sign[axis]: place[axis], f"t_{k}": cut},
            )
            for k, (axis, cut, _) in enumerate(way, 1)
        ]
        row = line(f"d_{t}/T", depth / len(trees), **{f"d_{t}": depth, "T": len(trees)})
        lead = f"Tree {t}: {level} splits, {left} of its points are left. Below 0: left of or below the split"
        more = [equation(lead, *cuts)] if cuts else []
        end = equation(
            "Depth, and the expected rest",
            line(f"d_{t} = q_{t} + c_{t}", depth, **{f"q_{t}": level, f"c_{t}": usual_depth(left)}),
        )
        rows.append(inside(row, *more, end))
        ways = way
    mean = sum(row["value"] for row in rows)
    strange = 2 ** (-mean / usual)
    drawn, box = [], [-R, -R, R, R]
    for axis, cut, below in ways:
        ends = [[cut, box[1]], [cut, box[3]]] if axis == 0 else [[box[0], cut], [box[2], cut]]
        drawn.append(ends)
        box[axis + 2 if below else axis] = cut
    math = [
        equation(f"Mean depth in {len(trees)} trees", largest(rows, 400, mean), total=("E", mean)),
        equation("Anomaly score", line("s = 2^(-E/c)", strange, E=mean, c=usual)),
    ]
    return strange, math, [lines(drawn, 0, width=1.6, alpha=0.9)]


def _isolated(total, trees, size, strange, x):
    """The score of the strangest point, from its mean depth in all trees so far."""
    top, usual = int(strange.argmax()), usual_depth(size)
    at = x[top]
    text = "c = 2*(log(n - 1) + 0.5772156649) - 2*(n - 1)/n"
    return [
        equation(
            "Expected depth in a random tree of n points",
            line(text, usual, n=size) if size > 2 else line("c", usual),
        ),
        about(
            equation(
                f"Highest anomaly score, point {top + 1}: D is the sum of its depths in T trees",
                line("E = D/T", total[top] / trees, D=total[top], T=trees),
                line("s = 2^(-E/c)", strange[top], E=total[top] / trees, c=usual),
            ),
            at,
        ),
    ]


def outlier_factor(far, near, k):
    """`far`: sorted distances to all points and `near`: which ones, for the points and for places."""
    (own_far, own_near), (place_far, place_near) = far, near
    edge = own_far[:, k - 1]  # how far the k-th neighbour of every point is

    def thickness(distances, who):
        return 1 / (np.maximum(distances[:, :k], edge[who[:, :k]]).mean(axis=1) + 1e-10)

    thick = thickness(own_far, own_near)
    return [
        thick[who[:, :k]].mean(axis=1) / thickness(distances, who)
        for distances, who in ((own_far, own_near), (place_far, place_near))
    ]


def neighbours(x, places, most):
    """The nearest points of the points themselves, without each one, and of places."""
    pairs = []
    for own, group in ((True, x), (False, places)):
        far = np.sqrt(((group[:, None] - x) ** 2).sum(axis=2))
        if own:
            np.fill_diagonal(far, np.inf)
        who = np.argsort(far, axis=1, kind="stable")[:, :most]
        pairs.append((np.take_along_axis(far, who, axis=1), who))
    return pairs


def _thin(far, near, k, top, factor, x):
    """The outlier factor of one point: its density against that of its neighbours."""
    edge, who = far[:, k - 1], near[top, :k]
    reach = np.maximum(far[:, :k], edge[near[:, :k]]).mean(axis=1)
    thick = 1 / (reach + 1e-10)
    rows = [
        about(line(f"max(d_{i + 1}, e_{i + 1})/k", max(d, edge[i]) / k, **{f"d_{i + 1}": d, f"e_{i + 1}": edge[i], "k": k}), x[top], x[i])
        for d, i in zip(far[top, :k], who, strict=True)
    ]  # fmt: skip
    others = [
        about(line(f"ρ_{i + 1}/k", thick[i] / k, **{f"ρ_{i + 1}": thick[i], "k": k}), x[i])
        for i in who
    ]
    mean = thick[who].mean()
    lead = f"Point {top + 1} has the highest factor. Mean reachability distance to its {k} nearest neighbours"
    return [
        equation(lead, largest(rows, 5, reach[top]), total=("r", reach[top])),
        about(equation("Its density", line("ρ = 1/r", thick[top], r=reach[top])), x[top]),
        equation("Mean density of these neighbours", largest(others, 5, mean), total=("m", mean)),
        about(
            equation("Local outlier factor", line("LOF = m/ρ", factor, m=mean, ρ=thick[top])),
            x[top],
        ),
    ]


def _crowd(x, far, near, k, place, own):
    """The outlier factor at a place: its density, and that of every neighbour."""
    away = np.sqrt(((x - place) ** 2).sum(axis=1))
    if own is not None:
        away[own] = np.inf
    who = np.argsort(away, kind="stable")[:k]
    edge = far[:, k - 1]
    reach_of = np.maximum(far[:, :k], edge[near[:, :k]]).mean(axis=1)
    thick = 1 / (reach_of + 1e-10)
    reach = np.maximum(away[who], edge[who])

    def apart(i, name, a, b):
        return equation(
            f"Distance to point {i + 1}",
            line(f"{name} = sqrt((u - U_{i + 1})^2 + (v - V_{i + 1})^2)", np.hypot(*(a - b)),
                 u=a[0], v=a[1], **{f"U_{i + 1}": b[0], f"V_{i + 1}": b[1]}),
        )  # fmt: skip

    rows = [
        inside(
            line(f"max(d_{i + 1}, e_{i + 1})/k", r / k,
                 **{f"d_{i + 1}": away[i], f"e_{i + 1}": edge[i], "k": k}),
            apart(i, f"d_{i + 1}", place, x[i]),
            equation(
                f"e_{i + 1}: from point {i + 1} to its own neighbour {k}",
                line(f"e_{i + 1}", edge[i]),
            ),
        )
        for i, r in zip(who, reach, strict=True)
    ]  # fmt: skip

    def density(i):
        """The density of one neighbour, from its own neighbours."""
        others = near[i, :k]
        parts = [
            line(f"max(D_{j + 1}, e_{j + 1})/k", max(d, edge[j]) / k,
                 **{f"D_{j + 1}": d, f"e_{j + 1}": edge[j], "k": k})
            for d, j in zip(far[i, :k], others, strict=True)
        ]  # fmt: skip
        return [
            equation(
                f"Mean reachability distance of point {i + 1} to its {k} nearest neighbours",
                parts,
                total=(f"r_{i + 1}", reach_of[i]),
            ),
            equation(
                "",
                line(f"ρ_{i + 1} = 1/(r_{i + 1} + 1e-10)", thick[i], **{f"r_{i + 1}": reach_of[i]}),
            ),
        ]

    mean, own_thick = thick[who].mean(), 1 / (reach.mean() + 1e-10)
    others = [
        inside(line(f"ρ_{i + 1}/k", thick[i] / k, **{f"ρ_{i + 1}": thick[i], "k": k}), *density(i))
        for i in who
    ]
    factor = mean / own_thick
    math = [
        equation(
            f"Mean reachability distance to the {k} nearest points", rows, total=("r", reach.mean())
        ),
        equation("Density here", line("ρ = 1/(r + 1e-10)", own_thick, r=reach.mean())),
        equation("Mean density of these points", others, total=("m", mean)),
        equation(
            "Local outlier factor, and its logarithm as the score",
            line("LOF = m/ρ", factor, m=mean, ρ=own_thick),
            line("s = log(LOF)", np.log(factor), LOF=factor),
        ),
    ]
    ways = [np.array([place, x[i]]) for i in who]
    return float(np.log(factor)), math, [lines(ways, 0, alpha=0.9, width=1.4)]


def local(s):
    x, odd = make(s)
    most = min(s.neighbours, len(x) - 1)
    near = neighbours(x, GRID, most)

    def steps():
        seen = shown(most, 60)
        for k in range(1, most + 1):
            if k not in seen:
                continue
            strange, plane = outlier_factor(*near, k)
            top = int(strange.argmax())
            ways = [np.array([x[top], x[who]]) for who in near[0][1][top, :k]]
            yield (
                k,
                np.log(strange),
                np.log(plane),
                [lines(ways, 0, alpha=0.5, width=1)],
                f"The density at every point is compared with the density at its {k} nearest neighbours. A much lower density means an anomaly.",
                {"Highest outlier factor": f"{strange[top]:.1f}"},
                _thin(*near[0], k, top, strange[top], x),
                partial(_crowd, x, *near[0], k),
            )

    yield from _frames(s, x, odd, steps())


def distance(places, middle, spread):
    """The squared distance in units of the spread (Mahalanobis)."""
    away = places - middle
    return (away @ np.linalg.inv(spread) * away).sum(axis=1)


def _far_out(x, middle, spread, strange, count):
    """The Mahalanobis distance of the point that is farthest out."""
    top = int(strange.argmax())
    (p, q), (_, r) = np.linalg.inv(spread)
    mean = [
        line(f"μ_{j} = S_{j}/n", middle[j - 1], **{f"S_{j}": middle[j - 1] * count, "n": count})
        for j in (1, 2)
    ]
    u, v = x[top] - middle
    lead = f"Largest squared Mahalanobis distance, point {top + 1}. p, q and r are the inverse covariance"
    return [
        equation(f"Mean of the {count} points that are used", *mean),
        about(
            equation(
                lead,
                line("u = x_1 - μ_1", u, x_1=x[top, 0], μ_1=middle[0]),
                line("v = x_2 - μ_2", v, x_2=x[top, 1], μ_2=middle[1]),
                line("D^2 = p*u^2 + 2*q*u*v + r*v^2", strange[top], p=p, q=q, r=r, u=u, v=v),
            ),
            x[top],
        ),
    ]


def _from_middle(x, used, middle, spread, place, _own):
    """The Mahalanobis distance of a place, with the mean and the covariance down to the points."""
    n = len(used)
    (a, b), (_, c) = spread
    (p, q), (_, r) = np.linalg.inv(spread)
    u, v = place - middle
    far = float(p * u * u + 2 * q * u * v + r * v * v)
    off = x[used] - middle

    def mean(j):
        each = [(i + 1, x[i, j]) for i in used]
        lead = f"μ_{j + 1}: mean of the {n} points that are used"
        return mean_of(lead, "uv"[j], each, middle[j])

    def moment(name, j, k, value):
        rows = [
            line(f"(a_{i + 1} - μ_{j + 1})*(b_{i + 1} - μ_{k + 1})/n", off[t, j] * off[t, k] / n,
                 **{f"a_{i + 1}": x[i, j], f"b_{i + 1}": x[i, k], f"μ_{j + 1}": middle[j],
                    f"μ_{k + 1}": middle[k], "n": n})
            for t, i in enumerate(used)
        ]  # fmt: skip
        tiny = [line("1e-9", 1e-9)] if j == k else []
        what = f"variance of x_{j + 1}" if j == k else "covariance"
        return equation(f"{name}: {what} over the same points", rows, tiny, total=(name, value))

    det = a * c - b * b
    math = [
        equation(
            "Distance from the mean",
            inside(line("u = x_1 - μ_1", u, x_1=place[0], μ_1=middle[0]), mean(0)),
            inside(line("v = x_2 - μ_2", v, x_2=place[1], μ_2=middle[1]), mean(1)),
        ),
        equation(
            "Inverse of the covariance matrix",
            inside(
                line("det = A*C - B^2", det, A=a, B=b, C=c),
                moment("A", 0, 0, a),
                moment("B", 0, 1, b),
                moment("C", 1, 1, c),
            ),
            line("p = C/det", p, C=c, det=det),
            line("q = -B/det", q, B=b, det=det),
            line("r = A/det", r, A=a, det=det),
        ),
        equation(
            "Squared Mahalanobis distance",
            line("D^2 = p*u^2 + 2*q*u*v + r*v^2", far, p=p, q=q, r=r, u=u, v=v),
        ),
    ]
    return far, math, [lines([[middle, place]], 0, width=1.6)]


def gaussian(s):
    x, odd = make(s)
    kept = max(4, int(np.ceil(s.trusted * len(x))))

    def steps():
        trusted, before = np.ones(len(x), bool), None
        turn = np.linspace(0, 2 * np.pi, 80)
        for step in range(30):
            middle = x[trusted].mean(axis=0)
            spread = np.cov(x[trusted].T, bias=True) + 1e-9 * np.eye(2)
            strange = distance(x, middle, spread)
            wide, ways = np.linalg.eigh(spread)
            circle = np.column_stack([np.cos(turn), np.sin(turn)]) * np.sqrt(wide)
            rings = [middle + size * circle @ ways.T for size in (1, 2, 3)]
            settled = before is not None and (trusted == before).all()
            say = "A single Gaussian, fitted to all points including the anomalies."
            if step:
                say = f"Refitted to the {kept} points closest to the centre, without the others."
            if settled:
                say = "Converged: the same points are used as before."
            yield (
                step,
                strange,
                distance(GRID, middle, spread),
                [lines(rings, 0, width=1.6, alpha=0.8)],
                say,
                {"Points used for the fit": str(int(trusted.sum()))},
                _far_out(x, middle, spread, strange, int(trusted.sum())),
                partial(_from_middle, x, np.flatnonzero(trusted), middle, spread),
            )
            if settled:
                break
            before = trusted
            trusted = np.zeros(len(x), bool)
            trusted[np.argsort(strange, kind="stable")[:kept]] = True

    yield from _frames(s, x, odd, steps())


UNUSUAL = Lab(
    "Anomaly detection",
    "Most points come from one distribution, a few are scattered at random (orange). No method is told which. Yellow rings mark the points it flags, and the background is orange where a point would be flagged.",
    {
        "forest": Method(
            "Isolation forest",
            "Trees split the plane at random positions until every point is isolated. An outlier is isolated after few splits, a point inside a cluster needs many.",
            forest,
            (
                Dial("trees", "Trees", 100, 2, 300, whole=True),
                Dial("sample", "Points per tree", 64, 4, 256, whole=True),
                Dial("seed", "Seed of the method", 0, 0, 99, whole=True),
            ), asks="a point or any place: its anomaly score"),
        "local": Method(
            "Local outlier factor",
            "Compares the density around a point with the density around its neighbours. So a point next to a tight cluster can be an outlier at a distance that is normal elsewhere.",
            local,
            (Dial("neighbours", "Neighbours", 20, 2, 80, whole=True),), asks="a point or any place: its anomaly score"),
        "gaussian": Method(
            "Robust Gaussian (MCD)",
            "Fits one Gaussian to the subset of points with the smallest covariance determinant and ignores the rest.",
            gaussian,
            (Dial("trusted", "Share of points used for the fit", 0.75, 0.5, 1),), asks="a point or any place: its anomaly score"),
    },
    (
        Choice("shape", "Normal points", {"clouds": "Tight and loose cluster", "ring": "Ring", "one": "One elongated cluster"}),
        Dial("rows", "Number of normal points", 200, 40, 400, whole=True),
        Dial("odd", "Number of anomalies", 12, 1, 60, whole=True),
        Dial("named", "Share to flag (contamination)", 0.06, 0.01, 0.4),
        Dial("data_seed", "Seed of the points", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "Isolation forest",
            "Every tree splits at random positions. Isolated points are separated early, and the mean depth over a hundred trees gives the anomaly score.",
            "forest",
        ),
        Example(
            "Clusters of different density",
            "One cluster is tight and one is loose. The local outlier factor uses the neighbours of each point as its scale, so both are handled correctly. A single Gaussian covers both with one large ellipse and does worse.",
            "local",
        ),
        Example(
            "Inside the ring",
            "A point in the empty middle of the ring is an anomaly, but it is exactly at the mean of the data. A single Gaussian rates it as the most normal point of all.",
            "gaussian",
            {"shape": "ring"},
        ),
        Example(
            "60 anomalies, robust fit",
            "Sixty anomalies would stretch the ellipse. The robust fit uses only the closest 60 % and finds the real cluster. Set the share to 1 for the ordinary, non-robust fit.",
            "gaussian",
            {"shape": "one", "odd": 60, "named": 0.2, "trusted": 0.6},
        ),
    ),
    own=True,
)  # fmt: skip
