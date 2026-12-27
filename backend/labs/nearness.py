"""Groups that are found by nearness instead of by centres."""

import numpy as np

from labs.lab import Choice, Dial, Example, Frame, Lab, Method, dots, lines, number, shown
from services.data.cluster_data import KINDS, Recipe, make_cloud


def _cloud(s) -> tuple[np.ndarray, tuple]:
    kind = s.kind if s.rows else "own"
    added = tuple(tuple(map(float, one)) for one in s.added)
    cloud = make_cloud(
        Recipe(
            kind=kind,
            rows=max(s.rows, 1),
            noise=s.noise,
            seed=s.data_seed,
            groups=s.blobs,
            added=added,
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
    "ward": "Least added spread (Ward)",
    "single": "Nearest two points",
    "complete": "Furthest two points",
    "average": "Average of all pairs",
}


def merges(x, link):
    """Joins the two nearest groups until one is left. Yields (group kept, group taken in, distance)."""
    far, sizes = _far(x, x), np.ones(len(x))
    np.fill_diagonal(far, np.inf)
    alive = np.ones(len(x), dtype=bool)
    for _ in range(len(x) - 1):
        a, b = sorted(np.unravel_index(np.argmin(far), far.shape))
        gap, da, db = far[a, b], far[a], far[b]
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


def joining(s):
    """Hierarchical grouping, from single points up to the wanted number of groups."""
    x, box = _cloud(s)
    count = max(len(x) - s.groups, 0)
    steps = list(merges(x, s.link))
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
                "Every point is a group of its own."
                if not k
                else f"The two nearest groups have become one. {left} {'is' if left == 1 else 'are'} left.",
                layers,
                [
                    (str(left), "group" if left == 1 else "groups"),
                    (number(height), "apart when joined"),
                ],
                {"apart when joined": height},
                {
                    "Next join": number(following) if following is not None else "–",
                    "Silhouette": number(score) if score is not None else "–",
                },
                box,
            )
        if k < count:
            a, b, _ = steps[k]
            here, there = np.flatnonzero(labels == a), np.flatnonzero(labels == b)
            i, j = np.unravel_index(np.argmin(far[np.ix_(here, there)]), (len(here), len(there)))
            joined.append([x[here[i]], x[there[j]]])
            labels[labels == b] = a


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
        ways.append((k, move, walkers.copy(), done))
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
    for k, move, places, done in ways:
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
            f"All have arrived: {len(tops)} {'top' if len(tops) == 1 else 'tops'}, so many groups."
            if done
            else "Every walker goes to the average of the points around it.",
            layers,
            [(str(len(tops)) if done else "?", "groups found"), (number(move), "longest move")],
            {"longest move": move},
            {
                "Points": str(len(x)),
                "Silhouette": number(score)
                if done and (score := silhouette(x, labels)) is not None
                else "–",
            },
            box,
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
    waves /= np.abs(waves).max(axis=0)
    facts = {
        "Edges": str(len(a)),
        "Slowest vibrations": ", ".join(number(max(v, 0)) for v in slow[: min(groups + 1, 6)]),
    }

    def frame(step, say, layers, score=None):
        scores = [
            (str(groups), "groups wanted"),
            ("–" if score is None else number(score), "silhouette in the vibrations"),
        ]
        return Frame(step, say, layers, scores, {"silhouette in the vibrations": score}, facts, box)

    yield frame(0, "Points without a net.", [dots(x, "soft")])
    yield frame(1, f"Every point is tied to its {most} nearest points.", [edges, dots(x, "ink")])
    for k in range(groups):
        say = f"Vibration {k + 1} of the net, blue one way and orange the other, at a speed of {number(max(slow[k], 0))}."
        yield frame(2 + k, say, [edges, dots(x, "ink", tone=waves[:, k])])
    # k-means in the space of the vibrations. It begins with points far from each other.
    centres = [int(np.argmax(np.abs(waves).sum(axis=1)))]
    while len(centres) < groups:
        centres.append(int(np.argmax(_far(waves, waves[centres]).min(axis=1))))
    centre, labels = waves[centres], None
    for k in range(50):
        new = _far(waves, centre).argmin(axis=1)
        done = labels is not None and np.array_equal(new, labels)
        labels = new
        say = "Points that vibrate alike are one group."
        yield frame(
            2 + groups + k,
            say + (" Nothing changes any more." if done else ""),
            [edges, dots(x, _by_size(labels))],
            silhouette(waves, labels),
        )
        if done:
            return
        centre = np.stack(
            [
                waves[labels == g].mean(axis=0) if np.any(labels == g) else centre[g]
                for g in range(groups)
            ]
        )


GROUPS = Dial("groups", "Groups", 3, 1, 8, whole=True)
SHAPES = {name: label for name, label in KINDS.items() if name != "own"}

NEARNESS = Lab(
    "Groups by nearness",
    "Three ways to find groups that need no centre: join what is nearest, climb to where it is densest, or listen to how a net vibrates.",
    {
        "joining": Method(
            "Hierarchical grouping",
            "Begins with every point alone and joins the two nearest groups, again and again. What nearest means is up to you.",
            joining,
            (Choice("link", "Distance of two groups", LINKS), GROUPS),
        ),
        "uphill": Method(
            "Mean shift",
            "Every point sends a walker uphill to where the points are densest. Those that end at the same top are one group. Nobody has to say how many there are.",
            uphill,
            (
                Choice("window", "Window", {"soft": "Soft (Gaussian)", "sharp": "With an edge"}),
                Dial("width", "Width of the window", 0.3, 0.05, 2, fine=True),
            ),
        ),
        "spectral": Method(
            "Spectral grouping",
            "Ties every point to its neighbours and looks at the slowest vibrations of this net. Parts that hang together move together.",
            spectral,
            (GROUPS, Dial("neighbours", "Neighbours of a point", 8, 1, 40, whole=True)),
        ),
    },
    (
        Choice("kind", "Shape", SHAPES),
        Dial("rows", "Points", 150, 0, 250, whole=True),
        Dial("blobs", "Blobs, if it is blobs", 3, 1, 8, whole=True),
        Dial("noise", "Noise", 0.08, 0, 0.5),
        Dial("data_seed", "Seed of the points", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "Two moons, one net",
            "No centre could part them. The second vibration of the net is blue on one moon and orange on the other.",
            "spectral",
            {"kind": "moons", "noise": 0.04, "groups": 2},
        ),
        Example(
            "Join what is nearest",
            "The first joins are short. A long one at the end tells that two groups are joined that do not belong together.",
            "joining",
            {"groups": 1},
        ),
        Example(
            "A chain of nearest points",
            "With the nearest two points as distance, a group can follow any shape.",
            "joining",
            {"kind": "moons", "noise": 0.04, "groups": 2, "link": "single"},
        ),
        Example(
            "Uphill to the densest place",
            "The number of groups comes out by itself. Make the window narrower, and there are more tops.",
            "uphill",
        ),
    ),
    clicks="Click to add a point",
)
