"""Groups that are found by nearness instead of by centres."""

from functools import partial

import numpy as np

from core.told import about, equation, inside, largest, line, note
from labs.lab import (
    Asked,
    Choice,
    Dial,
    Example,
    Frame,
    Lab,
    Method,
    dots,
    lines,
    nearest,
    number,
    of_desk,
    shown,
)
from services.data.cluster_data import KINDS, Recipe, make_cloud
from services.data.given import spread

MOST_GIVEN = 300  # rows of a table, or a merge of all would take too many steps


def _cloud(s) -> tuple[np.ndarray, tuple]:
    own = of_desk(s)
    some = own.plane()[spread(len(own.rows), MOST_GIVEN)] if own else np.empty((0, 2))
    given = tuple(map(tuple, some.tolist()))
    kind = s.kind if s.rows else "own"
    added = tuple(tuple(map(float, one)) for one in s.added)
    cloud = make_cloud(
        Recipe(
            kind=kind,
            rows=max(s.rows, 1),
            noise=s.noise,
            seed=s.data_seed,
            groups=s.blobs,
            spread=2.5 * s.noise,  # 0.2 with the usual noise
            added=added,
            given=given,
        )
    )
    r = cloud.reach * 1.05
    return cloud.x, (-r, -r, r, r)


def _far(a, b) -> np.ndarray:
    return np.sqrt(((a[:, None] - b[None]) ** 2).sum(axis=2))


def silhouette(x, labels) -> float | None:
    """How much nearer the own group is than the next one: 1 is best."""
    names = np.unique(labels)
    if len(names) < 2 or len(names) >= len(x):
        return None
    far = _far(x, x)
    sums = np.stack([far[:, labels == name].sum(axis=1) for name in names], axis=1)
    sizes = np.array([(labels == name).sum() for name in names])
    own = np.searchsorted(names, labels)
    rows = np.arange(len(x))
    inside = sums[rows, own] / np.maximum(sizes[own] - 1, 1)
    means = sums / sizes
    means[rows, own] = np.inf
    outside = means.min(axis=1)
    each = np.where(sizes[own] == 1, 0, (outside - inside) / np.maximum(inside, outside))
    return float(each.mean())


def _by_size(labels) -> np.ndarray:
    """The same groups with 0 for the largest one."""
    names, first, sizes = np.unique(labels, return_index=True, return_counts=True)
    order = names[np.lexsort([first, -sizes])]
    return np.argsort(order)[np.searchsorted(np.sort(order), labels)]


LINKS = {
    "ward": "Ward (least added variance)",
    "single": "Single (nearest points)",
    "complete": "Complete (furthest points)",
    "average": "Average (all pairs)",
}


_MERGE = "Merge of a and b, distance to the nearest other cluster c"
_LAST = "Distance of the last merge, from the merge before it"


def _joined(link, gap, da, db, a, b, c, new):
    """How far the joined group is from the nearest other one c."""
    both, sizes = {"d_ac": da, "d_bc": db}, {"n_a": a, "n_b": b}
    text, given = {
        "single": ("min(d_ac, d_bc)", both),
        "complete": ("max(d_ac, d_bc)", both),
        "average": ("(n_a*d_ac + n_b*d_bc)/(n_a + n_b)", both | sizes),
        "ward": (
            "sqrt(((n_a + n_c)*d_ac^2 + (n_b + n_c)*d_bc^2 - n_c*d_ab^2)/(n_a + n_b + n_c))",
            both | sizes | {"n_c": c, "d_ab": gap},
        ),
    }[link]
    return [line("d_ab", gap), line(f"d_new = {text}", new, **given)]


def merges(x, link, math=None):
    """Joins the two nearest groups until one is left. Yields (group kept, group taken in, distance)."""
    far, sizes = _far(x, x), np.ones(len(x))
    np.fill_diagonal(far, np.inf)
    alive, math = np.ones(len(x), dtype=bool), [] if math is None else math
    for _ in range(len(x) - 1):
        a, b = sorted(np.unravel_index(np.argmin(far), far.shape))
        gap, da, db = far[a, b], far[a], far[b]
        da_, db_, sizes_ = da.copy(), db.copy(), sizes.copy()
        yield a, b, float(gap)
        if link == "single":
            new = np.minimum(da, db)
        elif link == "complete":
            new = np.maximum(da, db)
        elif link == "average":
            new = (sizes[a] * da + sizes[b] * db) / (sizes[a] + sizes[b])
        else:
            total = sizes[a] + sizes[b] + sizes
            squares = (sizes[a] + sizes) * da**2 + (sizes[b] + sizes) * db**2 - sizes * gap**2
            new = np.sqrt(np.where(alive, squares, np.inf) / total)
        alive[b] = False
        sizes[a] += sizes[b]
        far[a] = far[:, a] = np.where(alive, new, np.inf)
        far[b] = far[:, b] = np.inf
        far[a, a] = np.inf
        if left := np.flatnonzero(np.isfinite(far[a])).tolist():
            c = min(left, key=lambda k: far[a, k])
            math.append(
                _joined(link, gap, da_[c], db_[c], sizes_[a], sizes_[b], sizes_[c], far[a, c])
            )
        else:
            # Only two were left, and their distance is the one the merge before has given.
            math.append(math[-1][1:] or math[-1])


def _apart(x, i, j, name):
    """The distance between two points from their coordinates."""
    return line(
        f"{name} = sqrt((u_{i + 1} - u_{j + 1})^2 + (v_{i + 1} - v_{j + 1})^2)",
        np.hypot(*(x[i] - x[j])),
        **{
            f"u_{i + 1}": x[i, 0],
            f"u_{j + 1}": x[j, 0],
            f"v_{i + 1}": x[i, 1],
            f"v_{j + 1}": x[j, 1],
        },
    )


def _linked(x, link, here, there, g):
    """The distance between two clusters as the linkage defines it, and the pairs behind it."""
    far, a, b = _far(x[here], x[there]), len(here), len(there)
    if link in ("single", "complete"):
        at = far.argmin() if link == "single" else far.argmax()
        i, j = np.unravel_index(at, far.shape)
        i, j = here[i], there[j]
        word = "closest" if link == "single" else "most distant"
        row = line(f"D_{g}", far.flat[at])
        return inside(
            row,
            equation(f"Points {i + 1} and {j + 1}, the {word} pair", _apart(x, i, j, f"D_{g}")),
        ), [x[i], x[j]]
    if link == "average":
        n = a * b
        each = [
            inside(
                line(
                    f"d_{i + 1}_{j + 1}/m",
                    far[p, q] / n,
                    **{f"d_{i + 1}_{j + 1}": far[p, q], "m": n},
                ),
                equation("", _apart(x, i, j, f"d_{i + 1}_{j + 1}")),
            )
            for p, i in enumerate(here)
            for q, j in enumerate(there)
            if n <= 60
        ]
        mean = far.mean()
        row = line(f"D_{g} = S/m", mean, S=far.sum(), m=n)
        lead = f"Mean over all {n} pairs"
        more = [equation(lead, each, total=(f"D_{g}", mean))] if each else []
        return inside(row, *more) if more else row, [x[here].mean(axis=0), x[there].mean(axis=0)]
    (p, q), (c, d) = x[here].mean(axis=0), x[there].mean(axis=0)
    gap = np.hypot(p - c, q - d)
    names = {"n_0": a, f"n_{g}": b, f"r_{g}": gap}
    text = f"D_{g} = sqrt(2*n_0*n_{g}/(n_0 + n_{g}))*r_{g}"
    row = line(text, np.sqrt(2 * a * b / (a + b)) * gap, **names)
    lead = "Distance between the centers of both clusters"
    centres = line(f"r_{g} = sqrt((p - c)^2 + (q - e)^2)", gap, p=p, c=c, q=q, e=d)
    return inside(row, equation(lead, centres)), [(p, q), (c, d)]


def _member(x, link, labels, past, u, v):
    """Why a point is in its cluster: the merges that made it, and how far all others are from it."""
    i = nearest(x, u, v)
    own, place = np.flatnonzero(labels == labels[i]), dots([x[i]], "ink", ring=True, size=1.4)
    members = set(own.tolist())
    made = [
        line(f"m_{k}", height)
        for k, (a, b, height) in enumerate(past, 1)
        if a in members and b in members
    ]
    lead = f"Point {i + 1}: its cluster has {len(own)} point{'s' * (len(own) > 1)}"
    math = [equation(lead, note("points", len(own)))]
    if made:
        math.append(equation("Distances of the merges that made it, by step", made))
    found, ways = [], []
    for g, other in enumerate((one for one in np.unique(labels) if one != labels[i]), 1):
        row, way = _linked(x, link, own, np.flatnonzero(labels == other), g)
        found.append((row["value"], row, way))
    found = sorted(found, key=lambda one: one[0])[:8]
    if found:
        lead = f"Distance of its cluster to the {len(found)} nearest others. The smallest of all pairs is merged next"
        math.append(equation(lead, [row for _, row, _ in found], best="min"))
        ways = [lines([found[0][2]], "ink", width=1.6, dash=True)]
    return Asked(
        f"Point {i + 1}",
        tuple(x[i]),
        math,
        [dots(x[own], "ink", ring=True, size=0.9), *ways, place],
    )


def joining(s):
    """Hierarchical grouping, from single points up to the wanted number of groups."""
    x, box = _cloud(s)
    count = max(len(x) - s.groups, 0)
    math = []
    steps = list(merges(x, s.link, math))
    end = np.arange(len(x))
    for a, b, _ in steps[:count]:
        end[end == b] = a
    color, labels, joined, far = _by_size(end), np.arange(len(x)), [], _far(x, x)
    seen = {count - k for k in shown(count)}  # the last joins are the ones to look at
    for k in range(count + 1):
        if k in seen:
            many = np.bincount(labels, minlength=len(x))[labels] > 1
            layers = [lines([path for path in joined], "soft", alpha=0.55, width=1.3)]
            layers += [dots(x[~many], "soft"), dots(x[many], color[many])]
            if k:
                layers.append(lines([joined[-1]], "ink", width=2.6))
            left = len(x) - k
            height = steps[k - 1][2] if k else 0.0
            following = steps[k][2] if k < len(steps) else None
            score = silhouette(x, labels) if left <= 30 else None
            yield Frame(
                k,
                "Every point is its own cluster."
                if not k
                else f"The two closest clusters were merged. {left} {'is' if left == 1 else 'are'} left.",
                layers,
                [
                    (str(left), "group" if left == 1 else "groups"),
                    (number(height), "distance of the merge"),
                ],
                {"distance of the merge": height},
                {
                    "Next merge": number(following) if following is not None else "–",
                    "Silhouette": number(score) if score is not None else "–",
                },
                box,
                [equation(_MERGE if k < len(x) - 1 else _LAST, math[k - 1])] if k else [],
                partial(_member, x, s.link, labels.copy(), tuple(steps[:k])),
            )
        if k < count:
            a, b, _ = steps[k]
            here, there = np.flatnonzero(labels == a), np.flatnonzero(labels == b)
            i, j = np.unravel_index(np.argmin(far[np.ix_(here, there)]), (len(here), len(there)))
            joined.append([x[here[i]], x[there[j]]])
            labels[labels == b] = a


def _climb(s, x, walkers, weight, far, target):
    """Where the point goes that moves the furthest: its first coordinate."""
    at = int(((target - walkers) ** 2).sum(axis=1).argmax())
    whole, rows = weight[at].sum(), []
    for i, (w, d) in enumerate(zip(weight[at], far[at], strict=True), 1):
        row = line(
            f"w_{i}*x_{i}/W",
            w * x[i - 1, 0] / whole,
            **{f"w_{i}": w, f"x_{i}": x[i - 1, 0], "W": whole},
        )
        row = about(row, x[i - 1])
        if s.window == "soft":
            row = inside(
                row,
                equation(
                    "", line(f"w_{i} = exp(-d_{i}^2/(2*h^2))", w, **{f"d_{i}": d, "h": s.width})
                ),
            )
        rows.append(row)
    lead = f"Point {at + 1}, new first coordinate"
    return [
        equation(lead, largest(rows, 8, target[at, 0]), total=("x_new", target[at, 0])),
        equation(
            "Shift",
            line(
                "Δ = x_new - x_old",
                target[at, 0] - walkers[at, 0],
                x_new=target[at, 0],
                x_old=walkers[at, 0],
            ),
        ),
    ]


def _pulled(s, x, walkers, u, v):
    """Where a walker at a place goes: the mean of all points, the near ones count more."""
    i = nearest(walkers, u, v)
    on = np.hypot(*(walkers[i] - (u, v))) < 0.06
    place = walkers[i] if on else np.array([u, v])
    far = np.sqrt(((x - place) ** 2).sum(axis=1))
    weight = np.exp(-(far**2) / (2 * s.width**2)) if s.window == "soft" else (far <= s.width) * 1.0
    whole = weight.sum()
    what = f"Walker of point {i + 1}" if on else f"Place ({number(place[0])}, {number(place[1])})"
    mark = dots([place], "ink", ring=True, size=1.4)
    if whole < 1e-280:
        lead = "No point lies within the bandwidth, so a walker here stays"
        return Asked(what, tuple(place), [equation(lead, line("S", whole))], [mark])
    new, names = weight @ x / whole, "uv"

    def below(i):
        gap = line(
            f"d_{i + 1} = sqrt((u - u_{i + 1})^2 + (v - v_{i + 1})^2)", far[i],
            u=place[0], v=place[1], **{f"u_{i + 1}": x[i, 0], f"v_{i + 1}": x[i, 1]},
        )  # fmt: skip
        if s.window == "soft":
            w = line(
                f"w_{i + 1} = exp(-d_{i + 1}^2/(2*h^2))",
                weight[i],
                **{f"d_{i + 1}": far[i]},
                h=s.width,
            )
        else:
            w = note(f"w_{i + 1}: 1 within the bandwidth {number(s.width)}", weight[i])
        return equation(f"Point {i + 1}", gap, w)

    order = [int(k) for k in np.argsort(far, kind="stable") if weight[k] > 0]
    sums = [
        equation(
            f"New {name}: weighted mean over the points",
            largest(
                [
                    inside(
                        line(f"w_{i + 1}*{name}_{i + 1}/S", weight[i] * x[i, axis] / whole,
                             **{f"w_{i + 1}": weight[i], f"{name}_{i + 1}": x[i, axis], "S": whole}),
                        below(i),
                    )
                    for i in order
                ],
                80, new[axis],
            ),
            total=(f"{name}_new", new[axis]),
        )
        for axis, name in enumerate(names)
    ]  # fmt: skip
    size = float(np.hypot(*(new - place)))
    math = [
        *sums,
        equation(
            "Length of the shift",
            line("m = sqrt((u_new - u)^2 + (v_new - v)^2)", size, u_new=new[0], u=place[0],
                 v_new=new[1], v=place[1]),
        ),
    ]  # fmt: skip
    return Asked(
        what, tuple(place), math, [lines([[place, new]], 0, width=2.4), dots([new], 0), mark]
    )


def uphill(s):
    """Mean shift: a copy of every point climbs to where the points are densest."""
    x, box = _cloud(s)
    walkers, trail = x.copy(), [x.copy()]
    ways, seen = [], shown(300, 60)
    for k in range(301):
        far = _far(walkers, x)
        weight = (
            np.exp(-(far**2) / (2 * s.width**2)) if s.window == "soft" else (far <= s.width) * 1.0
        )
        target = weight @ x / weight.sum(axis=1, keepdims=True)
        move = float(np.sqrt(((target - walkers) ** 2).sum(axis=1)).max())
        done = move < 1e-4 * s.width or k == 300
        ways.append((k, move, walkers.copy(), done, _climb(s, x, walkers, weight, far, target)))
        if done:
            break
        walkers = target
    # Walkers that ended at the same top belong together.
    ends, tops, labels = ways[-1][2], [], np.empty(len(x), dtype=int)
    for i, end in enumerate(ends):
        near = [t for t, top in enumerate(tops) if np.hypot(*(top - end)) < s.width / 2]
        if not near:
            tops.append(end)
        labels[i] = near[0] if near else len(tops) - 1
    color, still = _by_size(labels), dots(x, "soft", alpha=0.45, size=0.7)
    ground = dots(x, color, alpha=0.5, size=0.7)
    for k, move, places, done, math in ways:
        if k:
            trail.append(places)
        if k not in seen and not done:
            continue
        paths = lines(np.stack(trail[-25:], axis=1), "soft", alpha=0.35, width=1)
        layers = [ground if done else still, paths, dots(places, color if done else "ink")]
        if done:
            layers.append(dots(tops, "ink", ring=True))
        yield Frame(
            k,
            f"Converged: {len(tops)} {'mode' if len(tops) == 1 else 'modes'}, one cluster each."
            if done
            else "Every point moves to the weighted mean of its neighbourhood.",
            layers,
            [(str(len(tops)) if done else "?", "clusters found"), (number(move), "largest shift")],
            {"largest shift": move},
            {
                "Points": str(len(x)),
                "Silhouette": number(score)
                if done and (score := silhouette(x, labels)) is not None
                else "–",
            },
            box,
            math,
            partial(_pulled, s, x, places),
        )


def _quiet(k, wave, a, b, value):
    """An eigenvalue is the sum over all edges of how much the wave differs at their ends."""
    rows = [
        line(
            f"(z_{i + 1} - z_{j + 1})^2",
            round((wave[i] - wave[j]) ** 2, 20),
            **{f"z_{i + 1}": wave[i], f"z_{j + 1}": wave[j]},
        )
        for i, j in zip(a, b, strict=True)
    ]
    lead = f"Eigenvalue {k + 1}, sum over the edges"
    return equation(lead, largest(rows, 8, value), total=(f"λ_{k + 1}", round(value, 14)))


def _assigned(waves, centre, labels, at=None):
    """The point that is the least sure of its group, or `at`: its squared distance to every centre."""
    far = _far(waves, centre)
    order = np.sort(far, axis=1)
    if at is None:
        # Two that are equally unsure stay in their order, whatever the last digit says.
        at = int((order[:, 1] - order[:, 0]).round(9).argmin()) if far.shape[1] > 1 else 0
    rows = []
    for g, one in enumerate(centre, 1):
        parts = [
            line(f"(z_{i} - m_{g}{i})^2", (z - m) ** 2, **{f"z_{i}": z, f"m_{g}{i}": m})
            for i, (z, m) in enumerate(zip(waves[at], one, strict=True), 1)
        ]
        rows.append(
            inside(
                line(f"D_{g}", far[at, g - 1] ** 2),
                equation("", parts, total=(f"D_{g}", far[at, g - 1] ** 2)),
            )
        )
    lead = f"Point {at + 1}, squared distance to every center"
    return equation(lead, rows, best=int(labels[at]))


def _tied(x, net, far, most, u, v):
    """The edges of a point in the neighbour graph, by the distances that made them."""
    i = nearest(x, u, v)
    friends = np.flatnonzero(net[i])
    friends = friends[np.argsort(far[i, friends], kind="stable")]
    rows = [
        inside(line(f"d_{j + 1}", far[i, j]), equation("", _apart(x, i, j, f"d_{j + 1}")))
        for j in friends
    ]
    lead = f"Point {i + 1}: distances to the points it is connected to. One of both has the other among its {most} nearest"
    math = [equation(lead, rows), equation("Its degree", note("edges", len(friends)))]
    layers = [
        lines([[x[i], x[j]] for j in friends], 0, width=1.6),
        dots([x[i]], "ink", ring=True, size=1.4),
    ]
    return Asked(f"Point {i + 1}", tuple(x[i]), math, layers)


def _vibrating(x, net, degree, wave, value, k, u, v):
    """The value of an eigenvector at a point: the sum of its neighbours, divided by one number."""
    i = nearest(x, u, v)
    friends = np.flatnonzero(net[i])
    share = degree[i] * (1 - value)
    rows = [
        line(
            f"z_{j + 1}/(D*(1 - λ))",
            wave[j] / share,
            **{f"z_{j + 1}": wave[j]},
            D=degree[i],
            λ=value,
        )
        for j in friends
    ]
    lead = f"Point {i + 1} in eigenvector {k + 1}: its neighbours, over its degree D and the eigenvalue"
    math = [equation(lead, rows, total=(f"z_{i + 1}", sum(row["value"] for row in rows)))]
    layers = [
        lines([[x[i], x[j]] for j in friends], 0, width=1.6),
        dots([x[i]], "ink", ring=True, size=1.4),
    ]
    return Asked(f"Point {i + 1}", tuple(x[i]), math, layers)


def _sorted_in(x, waves, centre, labels, u, v):
    """Which center is nearest to a point, in the space of the eigenvectors."""
    i = nearest(x, u, v)
    math = [_assigned(waves, centre, labels, i)]
    own = dots(x[labels == labels[i]], "ink", ring=True, size=0.9)
    return Asked(
        f"Point {i + 1}", tuple(x[i]), math, [own, dots([x[i]], "ink", ring=True, size=1.6)]
    )


def spectral(s):
    """Groups of a net: its slowest vibrations tell which points hang together."""
    x, box = _cloud(s)
    n, far = len(x), _far(x, x)
    groups, most = min(s.groups, n), min(s.neighbours, n - 1)
    near = np.zeros((n, n), dtype=bool)
    order = np.argsort(far, axis=1, kind="stable")[:, : most + 1]
    near[np.arange(n)[:, None], order] = True
    net = (near | near.T) * 1.0
    np.fill_diagonal(net, 0)
    degree = np.maximum(net.sum(axis=1), 1e-12)
    a, b = np.nonzero(np.triu(net))
    edges = lines(np.stack([x[a], x[b]], axis=1), "soft", alpha=0.35, width=1)
    slow, waves = np.linalg.eigh(np.eye(n) - net / np.sqrt(degree[:, None] * degree))
    waves = waves[:, :groups] / np.sqrt(degree)[:, None]
    flat = waves.copy()
    waves /= np.abs(waves).max(axis=0)
    facts = {
        "Edges": str(len(a)),
        "Smallest eigenvalues": ", ".join(number(max(v, 0)) for v in slow[: min(groups + 1, 6)]),
    }

    def frame(step, say, layers, score=None, math=(), ask=None):
        scores = [
            (str(groups), "clusters requested"),
            ("–" if score is None else number(score), "silhouette in the embedding"),
        ]
        return Frame(
            step,
            say,
            layers,
            scores,
            {"silhouette in the embedding": score},
            facts,
            box,
            [*math],
            ask,
        )

    yield frame(0, "The points, before the graph is built.", [dots(x, "soft")])
    yield frame(
        1,
        f"Neighbour graph: every point is connected to its {most} nearest points.",
        [edges, dots(x, "ink")],
        math=[
            equation(
                f"Laplacian, edge between points {a[0] + 1} and {b[0] + 1}",
                line(
                    "L_ij = -1/sqrt(D_i*D_j)",
                    -net[a[0], b[0]] / np.sqrt(degree[a[0]] * degree[b[0]]),
                    D_i=degree[a[0]],
                    D_j=degree[b[0]],
                ),
            )
        ],
        ask=partial(_tied, x, net, far, most),
    )
    for k in range(groups):
        say = f"Eigenvector {k + 1} of the graph Laplacian (blue and orange: opposite signs), eigenvalue {number(max(slow[k], 0))}."
        yield frame(
            2 + k,
            say,
            [edges, dots(x, "ink", tone=waves[:, k])],
            math=[_quiet(k, flat[:, k], a, b, slow[k])],
            ask=partial(_vibrating, x, net, degree, waves[:, k], float(slow[k]), k),
        )
    # k-means in the space of the vibrations. It begins with points far from each other.
    centres = [int(np.argmax(np.abs(waves).sum(axis=1)))]
    while len(centres) < groups:
        centres.append(int(np.argmax(_far(waves, waves[centres]).min(axis=1))))
    centre, labels = waves[centres], None
    for k in range(50):
        new = _far(waves, centre).argmin(axis=1)
        done = labels is not None and np.array_equal(new, labels)
        labels = new
        say = "k-means on the eigenvectors gives the clusters."
        yield frame(
            2 + groups + k,
            say + (" Converged." if done else ""),
            [edges, dots(x, _by_size(labels))],
            silhouette(waves, labels),
            [_assigned(waves, centre, labels)],
            partial(_sorted_in, x, waves, centre, labels),
        )
        if done:
            return
        centre = np.stack(
            [
                waves[labels == g].mean(axis=0) if np.any(labels == g) else centre[g]
                for g in range(groups)
            ]
        )


GROUPS = Dial("groups", "Clusters", 3, 1, 8, whole=True)
SHAPES = {name: label for name, label in KINDS.items() if name != "own"}

NEARNESS = Lab(
    "Hierarchical and spectral clustering",
    "Three clustering methods without centroids: merging the closest clusters, moving points to the modes of the density, and the eigenvectors of a neighbour graph.",
    {
        "joining": Method(
            "Hierarchical clustering",
            "Agglomerative: starts with single points and merges the two closest clusters in every step. The linkage defines the distance between clusters.",
            joining,
            (Choice("link", "Linkage", LINKS), GROUPS),
            asks="a point: why it is in its cluster",
        ),
        "uphill": Method(
            "Mean shift",
            "Every point moves uphill to a mode of the density. Points that end at the same mode form a cluster. The number of clusters is not set in advance.",
            uphill,
            (
                Choice("window", "Kernel", {"soft": "Gaussian", "sharp": "Flat"}),
                Dial("width", "Bandwidth", 0.3, 0.05, 2, fine=True, least=0.005, most=50),
            ),
            asks="a walker or any place: where it moves and why",
        ),
        "spectral": Method(
            "Spectral clustering",
            "Builds a neighbour graph and uses the eigenvectors of its Laplacian with the smallest eigenvalues. Connected parts get similar values.",
            spectral,
            (GROUPS, Dial("neighbours", "Neighbours per point", 8, 1, 40, whole=True)),
            asks="a point: its edges, its eigenvector values, its center",
        ),
    },
    (
        Choice("kind", "Shape", SHAPES),
        Dial("rows", "Points", 150, 0, 250, whole=True),
        Dial("blobs", "Blobs (for shape blobs)", 3, 1, 8, whole=True),
        Dial("noise", "Noise", 0.08, 0, 0.5, most=3),
        Dial("data_seed", "Seed of the points", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "Two moons, spectral",
            "k-means cannot separate them. The second eigenvector of the graph is blue on one moon and orange on the other.",
            "spectral",
            {"kind": "moons", "noise": 0.04, "groups": 2},
        ),
        Example(
            "Ward linkage",
            "The first merges are short. A long one at the end means that two separate clusters are being merged.",
            "joining",
            {"groups": 1},
        ),
        Example(
            "Single linkage",
            "With the distance between the nearest points, a cluster can follow any shape.",
            "joining",
            {"kind": "moons", "noise": 0.04, "groups": 2, "link": "single"},
        ),
        Example(
            "Mean shift",
            "The number of clusters follows from the bandwidth. A smaller bandwidth gives more modes.",
            "uphill",
        ),
        Example(
            "Bandwidth too large",
            "Every point sees almost all others, so all of them move to the same mode and one cluster is left.",
            "uphill",
            {"width": 3},
        ),
    ),
    clicks="Click to add a point",
    own=True,
)
