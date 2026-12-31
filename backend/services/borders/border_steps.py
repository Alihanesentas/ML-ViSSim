"""Ten ways to learn a border between two classes of points, each one step at a time.

Every function yields after each step a score for every place it was asked about, and what
there is to tell. The score is above 0 where it answers class 1. `y` holds 0 and 1.
What is told under `math` is a function: it writes the equations of the step for one of the places,
from its number, its name, and the numbers that the page gives to the training points.
"""

from dataclasses import dataclass

import numpy as np

from core.errors import InvalidInput
from core.told import equation
from services.borders import border_equations as math
from services.borders import border_trees as trees

MOST_PAIRS = 10_000  # steps of the support vector machine
CLOSE_ENOUGH = 1e-3  # and how far its border may be from the best one, as in scikit-learn


@dataclass(frozen=True)
class Learner:
    """The method and its settings. The same ones on the same points give the same steps."""

    method: str = "tree"
    seed: int = 0
    rounds: int = 20  # perceptron
    kernel: str = "round"
    cost: float = 1.0
    narrow: float = 1.0
    degree: int = 3
    neighbours: int = 5
    depth: int = 4
    least: int = 1
    trees: int = 50
    axes: int = 1
    rate: float = 0.3


# ---- Lines


def perceptron(x, y, places, learner: Learner, reach: float):
    """Looks at one point after the other, and turns the line only when it is wrong."""
    signs, line, bias = 2 * y - 1, np.zeros(2), 0.0
    order = np.random.default_rng(learner.seed).permutation(len(x))

    def score():
        long = np.linalg.norm(line)
        return (places @ line + bias) / (long or 1.0) / reach

    yield score(), {"round": 0, "line": [0.0, 0.0, 0.0]}
    for number in range(1, learner.rounds + 1):
        wrong = 0
        for i in order:
            if signs[i] * (x[i] @ line + bias) <= 0:
                old = np.append(line, bias)
                line, bias = line + signs[i] * x[i], bias + signs[i]
                new = np.append(line, bias)

                def told(_one, _name, names, i=i, old=old, new=new):
                    return math.turned(names[i], x[i], signs[i], old, new)

                wrong += 1
                yield (
                    score,
                    {
                        "round": number,
                        "point": int(i),
                        "line": [*line.tolist(), bias],
                        "math": told,
                    },
                )
        if not wrong:
            return


def kernel_of(learner: Learner, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if learner.kernel == "line":
        return a @ b.T
    if learner.kernel == "power":
        return (learner.narrow * (a @ b.T) + 1) ** learner.degree
    squares = (a**2).sum(axis=1)[:, None] + (b**2).sum(axis=1) - 2 * a @ b.T
    return np.exp(-learner.narrow * np.maximum(squares, 0))


def support_vectors(x, y, places, learner: Learner, reach: float):
    """The widest street between the classes. Each step moves the weights of the two points
    that are furthest from agreeing on where the border is (sequential minimal optimization).
    """
    signs, n = 2 * y - 1, len(x)
    alike, asked = kernel_of(learner, x, x), kernel_of(learner, places, x)
    alphas, slope, most = np.zeros(n), -np.ones(n), learner.cost

    def ends():
        away = -signs * slope
        up = np.where(signs > 0, alphas < most, alphas > 0)
        down = np.where(signs > 0, alphas > 0, alphas < most)
        return np.where(up, away, -np.inf), np.where(down, away, np.inf)

    def told(high, low, step=None, **more):
        bias, held = (high.max() + low.min()) / 2, alphas.copy()
        gap = float(high.max() - low.min())

        def score():
            # The edges of the street, at 1 and -1, are drawn at half the scale.
            return (asked @ (held * signs) + bias) / 2

        def written(one, name, names):
            found = []
            if step:
                i, j, away, before = step
                found = math.moved_pair(
                    learner, x, signs, names, i, j, alike, away, before, held, gap
                )
            *rows, total = math.decided(names, held, signs, asked[one], bias)
            lead = f"{name}: sum over the support vectors, k is their kernel value. Blue above 0"
            return [*found, equation(lead, *rows, total=total)]

        return score, {"weights": held, "gap": gap, "math": written, **more}

    high, low = ends()
    yield told(high, low)
    for _ in range(MOST_PAIRS):
        i = int(high.argmax())
        # The partner is the one with which the most is gained.
        far = high[i] - low
        bend = np.maximum(alike[i, i] + np.diag(alike) - 2 * alike[i], 1e-12)
        j = int(np.where(far > 0, far**2 / bend, -np.inf).argmax())
        move = min(
            far[j] / bend[j],
            most - alphas[i] if signs[i] > 0 else alphas[i],
            alphas[j] if signs[j] > 0 else most - alphas[j],
        )
        step = i, j, -signs * slope, alphas.copy()
        for k, way in ((i, signs[i]), (j, -signs[j])):
            alphas[k] = min(max(alphas[k] + way * move, 0.0), most)
            # What is left by rounding would count as a support vector.
            if alphas[k] < 1e-12 * most:
                alphas[k] = 0.0
            elif alphas[k] > most * (1 - 1e-12):
                alphas[k] = most
        slope += signs * (alike[:, i] - alike[:, j]) * move
        high, low = ends()
        yield told(high, low, step, pair=[i, j])
        if high.max() - low.min() <= CLOSE_ENOUGH:
            return


# ---- A shape for each class, or none


def shapes(x, y, places, learner: Learner, reach: float):
    """Bayes with one Gaussian for each class, after one more point each time.

    `naive`: the features do not go together. `linear`: both classes share one shape.
    """
    method, need = learner.method, 2 if learner.method == "naive" else 3
    for read in range(1, len(x) + 1):
        parts = [x[:read][y[:read] == side] for side in (0, 1)]
        if min(map(len, parts)) < need:
            continue
        middles = [part.mean(axis=0) for part in parts]
        spreads = [
            np.diag(part.var(axis=0)) if method == "naive" else np.cov(part.T, bias=True)
            for part in parts
        ]
        if method == "linear":
            both = sum(len(p) * s for p, s in zip(parts, spreads, strict=True)) / read
            spreads = [both, both]
        # Points on one line would have no width at all.
        spreads = [s + 1e-9 * np.eye(2) for s in spreads]

        def score(parts=parts, middles=middles, spreads=spreads):
            logs = [
                np.log(len(part)) + _gaussian(places, middle, spread)
                for part, middle, spread in zip(parts, middles, spreads, strict=True)
            ]
            return np.tanh((logs[1] - logs[0]) / 2)  # the chance of class 1, from -1 to 1

        def told(one, name, _names, parts=parts, middles=middles, spreads=spreads):
            return math.two_shapes(places[one], name, parts, middles, spreads, method == "naive")

        yield (
            score,
            {
                "read": read,
                "centres": [m.tolist() for m in middles],
                "spreads": [s.tolist() for s in spreads],
                "shares": [len(p) / read for p in parts],
                "math": told,
            },
        )


def _gaussian(places, middle, spread):
    away = places - middle
    inverse, (_, size) = np.linalg.inv(spread), np.linalg.slogdet(spread)
    return -0.5 * (size + np.einsum("ij,jk,ik->i", away, inverse, away))


def neighbours(x, y, places, learner: Learner, reach: float):
    """Asks the nearest points. Learning is only remembering, one more point each time."""
    squares = ((places[:, None] - x) ** 2).sum(axis=2)
    order = np.argsort(squares, axis=1, kind="stable")
    votes = y[order]
    for read in range(1, len(x) + 1):

        def score(read=read):
            known = order < read
            asked = known & (np.cumsum(known, axis=1) <= learner.neighbours)
            return 2 * (votes * asked).sum(axis=1) / min(read, learner.neighbours) - 1

        def told(one, name, names, read=read):
            near = squares[one, :read], min(read, learner.neighbours)
            return math.asked_nearest(places[one], name, x, y, names, *near)

        yield score, {"read": read, "math": told}


# ---- Trees


def one_tree(x, y, places, learner: Learner, reach: float):
    """Cuts the plane where the two sides become purest, the most useful cut first."""
    even = np.ones(len(x))
    for tree in trees.grow(x, y, even, learner.depth, learner.least, reach):
        said = trees.answers(tree, places, reach, lambda rows: 2 * y[rows].mean() - 1)
        cut, leaves = tree.cuts[-1] if tree.cuts else None, list(tree.leaves)

        def told(one, name, _names, cut=cut, leaves=leaves):
            leaf = math.leaf_of(leaves, places[one], reach)
            found = math.purer(x, y, cut, reach) if cut else []
            return [*found, math.blue_in(name, y, leaf.rows)]

        yield (
            said,
            {
                "cut": cut and {**vars(cut), "gain": 2 * cut.gain / len(x)},
                "leaves": len(tree.leaves),
                "math": told,
            },
        )


def forest(x, y, places, learner: Learner, reach: float):
    """Many trees, each from points drawn with replacement. All of them vote."""
    rng, n = np.random.default_rng(learner.seed), len(x)
    total, unseen, asked = np.zeros(len(places)), np.zeros(n), np.zeros(n)

    def axes():
        return (0, 1) if learner.axes == 2 else (int(rng.integers(2)),)

    for number in range(1, learner.trees + 1):
        rows = rng.integers(0, n, n)
        a, b = x[rows], y[rows]
        tree = trees.last(trees.grow(a, b, np.ones(n), learner.depth, learner.least, reach, axes))

        def share(held, b=b):
            return 2 * b[held].mean() - 1

        said, before = trees.answers(tree, places, reach, share), total / max(number - 1, 1)
        total += said
        out = np.setdiff1d(np.arange(n), rows)
        unseen[out] += trees.answers(tree, x[out], reach, share)
        asked[out] += 1
        known = asked > 0
        fair = float(((unseen[known] > 0) == (y[known] > 0)).mean()) if known.any() else None

        def told(one, name, _names, a=a, b=b, tree=tree, number=number, before=before):
            leaf = math.leaf_of(tree.leaves, places[one], reach)
            found = math.purer(a, b, tree.cuts[0], reach) if tree.cuts else []
            return [*found, *math.joined_forest(name, b, leaf.rows, number, before[one])]

        yield (
            total / number,
            {"trees": number, "unseen": fair, "leaves": len(tree.leaves), "math": told},
        )


def ada_boost(x, y, places, learner: Learner, reach: float):
    """Single cuts in a row. Points that were judged wrong weigh more for the next one."""
    weight, total, sum_of_words = np.full(len(x), 1 / len(x)), np.zeros(len(places)), 0.0
    for number in range(1, learner.trees + 1):
        used = weight
        tree = trees.last(trees.grow(x, y, weight, 1, 1, reach))

        def side(rows, used=used):
            return 1.0 if (used[rows] * (2 * y[rows] - 1)).sum() > 0 else -1.0

        own = trees.answers(tree, x, reach, side)
        wrong = (own > 0) != (y > 0)
        error = float(used[wrong].sum())
        if error >= 0.5 - 1e-12:
            if number == 1:
                raise InvalidInput("No single split is better than guessing on these points")
            return
        word = np.log((1 - error) / max(error, 1e-10))
        before, says = total, trees.answers(tree, places, reach, side)
        total, sum_of_words = total + word * says, sum_of_words + word
        weight = used * np.exp(word * wrong)
        weight = weight / weight.sum()
        cut = tree.cuts[0]
        step = used, wrong, error, float(word), weight
        answer = says, before, sum_of_words

        def told(one, name, names, step=step, answer=answer):
            says, before, words = answer
            return math.judged(name, names, *step, says[one], before[one], words)

        yield (
            total / sum_of_words,
            {
                "trees": number,
                "weights": used * len(x),
                "error": error,
                "word": float(word),
                "cut": vars(cut) | {"up": side(np.flatnonzero(x[:, cut.axis] > cut.at))},
                "math": told,
            },
        )
        if error <= 0:
            return


def gradient_boosting(x, y, places, learner: Learner, reach: float):
    """Small trees in a row. Each one learns what the sum of all before it still misses."""
    chance = min(max(y.mean(), 1e-6), 1 - 1e-6)
    start = np.log(chance / (1 - chance))
    own, total = np.full(len(x), start), np.full(len(places), start)

    def loss():
        return float(np.mean(np.logaddexp(0, own) - y * own))

    def begun(_one, _name, _names):
        return math.first_guess(chance, start)

    yield np.tanh(total / 2), {"trees": 0, "loss": loss(), "math": begun}
    for number in range(1, learner.trees + 1):
        now = 1 / (1 + np.exp(-own))
        rest = y - now
        tree = trees.last(trees.grow(x, rest, np.ones(len(x)), learner.depth, learner.least, reach))

        def step(rows, rest=rest, now=now):
            below = (now[rows] * (1 - now[rows])).sum()
            return learner.rate * rest[rows].sum() / below if below > 1e-150 else 0.0

        own, before = own + trees.answers(tree, x, reach, step), total
        total = total + trees.answers(tree, places, reach, step)
        done = tree, rest, now, before, own, loss()

        def told(one, name, names, done=done):
            tree, rest, now, before, own, loss = done
            rows = math.leaf_of(tree.leaves, places[one], reach).rows
            step = rows, learner.rate, before[one], own, loss
            return math.corrected(name, names, y, rest, now, *step)

        yield (
            np.tanh(total / 2),
            {
                "trees": number,
                "loss": loss(),
                "weights": np.abs(rest),
                "leaves": len(tree.leaves),
                "math": told,
            },
        )


METHODS = {
    "perceptron": ("Perceptron", perceptron),
    "street": ("Support vector machine", support_vectors),
    "naive": ("Naive Bayes", shapes),
    "linear": ("Linear discriminant analysis (LDA)", shapes),
    "square": ("Quadratic discriminant analysis (QDA)", shapes),
    "nearest": ("k-nearest neighbours", neighbours),
    "tree": ("Decision tree", one_tree),
    "forest": ("Random forest", forest),
    "ada": ("AdaBoost", ada_boost),
    "gradient": ("Gradient boosting", gradient_boosting),
}
KERNELS = {"line": "Linear", "power": "Polynomial", "round": "RBF"}
