"""Points that do not belong to the others, found in three ways without being told which ones."""

import numpy as np

from labs.lab import Choice, Dial, Example, Frame, Lab, Method, cells, dots, lines, percent, shown

R = 2.0
BOX = (-R, -R, R, R)
SIDE = 48
LINE = (np.arange(SIDE) + 0.5) / SIDE * 2 * R - R
GRID = np.stack([one.ravel() for one in np.meshgrid(LINE, LINE[::-1])], axis=1)
EULER = 0.5772156649015329


def make(s):
    """The points, and which of them were thrown in from anywhere."""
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
    for step, strange, plane, layers, say, facts in steps:
        limit = np.sort(strange)[-named]
        found = strange >= limit
        # Blue is usual, orange is strange, and nothing is where it cannot decide.
        wide = max(np.quantile(np.abs(plane - limit), 0.8), 1e-12)
        right = int((found & odd).sum())
        score = order(strange, odd)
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
                (percent(score), "chance that an odd one is stranger than a usual one"),
                (f"{right} of {int(odd.sum())}", "odd ones are among those it names"),
            ],
            {"in the right order": {"this method": score, "by chance": 0.5}},
            {"It names": f"{int(found.sum())} points", "Wrongly named": str(int((found & ~odd).sum())),
             **facts},
            BOX,
        )  # fmt: skip


def usual_depth(count):
    """How many cuts it takes on average until one of `count` points is alone."""
    if count <= 1:
        return 0.0
    if count == 2:
        return 1.0
    return 2 * (np.log(count - 1) + EULER) - 2 * (count - 1) / count


def _tree(sample, places, rng, most):
    """Cuts by chance until every point is alone. Gives the depth of all places, and the cuts."""
    depth, cuts = np.zeros(len(places)), []
    waiting = [(sample, np.arange(len(places)), 0, (-R, -R, R, R))]
    while waiting:
        points, here, level, box = waiting.pop()
        wide = np.ptp(points, axis=0) if len(points) else np.zeros(2)
        if level >= most or len(points) <= 1 or not wide.any():
            depth[here] = level + usual_depth(len(points))
            continue
        axis = int(rng.choice(np.flatnonzero(wide)))
        at = rng.uniform(points[:, axis].min(), points[:, axis].max())
        left, right = points[:, axis] < at, places[here, axis] < at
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
        total, seen = np.zeros(len(places)), shown(s.trees, 60)
        for tree in range(1, s.trees + 1):
            sample = x[rng.choice(len(x), size, replace=False)]
            depth, cuts = _tree(sample, places, rng, most)
            total += depth
            if tree not in seen:
                continue
            strange = 2 ** (-total / tree / usual_depth(size))
            yield (
                tree,
                strange[: len(x)],
                strange[len(x) :],
                [lines(cuts, "soft", alpha=0.45, width=1)],
                f"Tree {tree} cuts the plane by chance (gray). A point that is alone after a few cuts is strange.",
                {
                    "Cuts until alone, usual point": f"{(total / tree)[: len(x)][~odd].mean():.1f}",
                    "Cuts until alone, odd point": f"{(total / tree)[: len(x)][odd].mean():.1f}",
                },
            )

    yield from _frames(s, x, odd, steps())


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
                f"Every point is compared with its {k} nearest ones. If they stand much closer together than it does, it is strange.",
                {"Strangest point": f"{strange[top]:.1f} times as thin as around its neighbours"},
            )

    yield from _frames(s, x, odd, steps())


def distance(places, middle, spread):
    """The squared distance in units of the spread (Mahalanobis)."""
    away = places - middle
    return (away @ np.linalg.inv(spread) * away).sum(axis=1)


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
            say = "The usual points seem to make one cloud. All points say where it is, the odd ones as well."
            if step:
                say = f"The {kept} points nearest to its middle say again where the cloud is, without the others."
            if settled:
                say = "The same points are trusted as before, so it has arrived."
            yield (
                step,
                strange,
                distance(GRID, middle, spread),
                [lines(rings, 0, width=1.6, alpha=0.8)],
                say,
                {"Points it trusts": str(int(trusted.sum()))},
            )
            if settled:
                break
            before = trusted
            trusted = np.zeros(len(x), bool)
            trusted[np.argsort(strange, kind="stable")[:kept]] = True

    yield from _frames(s, x, odd, steps())


UNUSUAL = Lab(
    "Odd ones out",
    "Most points follow a rule, and a few were thrown in from anywhere (orange). No method is told which. The yellow rings are those it names, and the ground is orange where a point would be strange.",
    {
        "forest": Method(
            "Isolation forest",
            "Trees cut the plane at places drawn by lot until every point is alone. A point far from the others is alone soon, a point in a crowd needs many cuts.",
            forest,
            (
                Dial("trees", "Trees", 100, 2, 300, whole=True),
                Dial("sample", "Points for each tree", 64, 4, 256, whole=True),
                Dial("seed", "Seed of the method", 0, 0, 99, whole=True),
            ),
        ),
        "local": Method(
            "Local outlier factor",
            "Asks how thinly the points stand around a point, and compares that with its neighbours. So a point beside a tight group is strange at a distance that is usual elsewhere.",
            local,
            (Dial("neighbours", "Neighbours", 20, 2, 80, whole=True),),
        ),
        "gaussian": Method(
            "One robust Gaussian",
            "Believes that the usual points make one cloud, and looks for the ones that lie closest together (minimum covariance determinant).",
            gaussian,
            (Dial("trusted", "Share of the points it trusts", 0.75, 0.5, 1),),
        ),
    },
    (
        Choice("shape", "The usual points", {"clouds": "A tight and a loose cloud", "ring": "A ring", "one": "One long cloud"}),
        Dial("rows", "Usual points", 200, 40, 400, whole=True),
        Dial("odd", "Odd points", 12, 1, 60, whole=True),
        Dial("named", "Share it names as strange", 0.06, 0.01, 0.4),
        Dial("data_seed", "Seed of the points", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "Alone after a few cuts",
            "Every tree cuts at places drawn by lot. A point on its own is cut off early, and the average over a hundred trees tells who that is.",
            "forest",
        ),
        Example(
            "Strange beside whom?",
            "One group is tight and one is loose. The local outlier factor measures each point by its own neighbours, so both groups get their own scale. A single Gaussian lays one large ellipse over both and does worse.",
            "local",
        ),
        Example(
            "Inside the ring",
            "In the empty middle of the ring a point is strange, but it lies in the very middle of everything. A single Gaussian finds it the most usual of all.",
            "gaussian",
            {"shape": "ring"},
        ),
        Example(
            "Whom to trust",
            "Sixty odd points pull the ellipse wide. It trusts only the closest 60 % and settles on the real cloud. Set the share to 1 and the odd ones have their say again.",
            "gaussian",
            {"shape": "one", "odd": 60, "named": 0.2, "trusted": 0.6},
        ),
    ),
)  # fmt: skip
