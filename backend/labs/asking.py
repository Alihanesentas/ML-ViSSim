"""Active learning: answers are dear, so the learner says itself which point it wants to know."""

from functools import lru_cache

import numpy as np

from core.losses import share
from core.told import about, equation, largest, line, note, terms
from labs.flat import Flat, Steps
from labs.lab import Choice, Dial, Example, Frame, Lab, Method, cells, dots, lines, of_desk, percent

POINTS, NEW = 300, 1500
SQUARE = 2.2
ISLAND = np.array([-1.4, 1.5])


def moons(rng, n):
    y, t = rng.integers(0, 2, n), np.pi * rng.random(n)
    x = np.column_stack([np.cos(t), np.sin(t)])
    x[y == 1] = np.column_stack([1 - np.cos(t[y == 1]), 0.5 - np.sin(t[y == 1])])
    return 1.2 * (x + 0.12 * rng.normal(size=(n, 2)) - [0.5, 0.25]), y


def island(rng, n):
    """Two groups side by side, and a small piece of the one far out behind the other."""
    y = rng.integers(0, 2, n)
    x = np.where(y[:, None], [1.0, 0], [-1.0, 0]) + rng.normal(size=(n, 2)) * [0.33, 0.5]
    far = rng.random(n) < 0.12
    x[far], y[far] = ISLAND + 0.15 * rng.normal(size=(far.sum(), 2)), 1
    return x, y


def fog(rng, n):
    """On the right nobody can know the answer: it is drawn by lot."""
    x = rng.uniform(-1.9, 1.9, (n, 2))
    y = (x[:, 1] > 0.8 * np.sin(2 * x[:, 0])).astype(int)
    lost = x[:, 0] > 0.6
    y[lost] = rng.integers(0, 2, lost.sum())
    return x, y


GROUNDS = {"moons": moons, "island": island, "fog": fog}
HILLS = np.stack(np.meshgrid(np.linspace(-2, 2, 7), np.linspace(-2, 2, 7)), -1).reshape(-1, 2)


def seen(x):
    """49 soft hills. Far from all points their weights stay zero, and the answer is: I do not know."""
    away = ((x[:, None] - HILLS) ** 2).sum(axis=2)
    return np.column_stack([np.exp(-away / 0.72), np.full(len(x), 0.3)])


def chance(z):
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


class Hills:
    """Logistic regression on the soft hills. It knows how unsure its weights are (Laplace)."""

    hold = 0.05

    def __init__(self, x, y, _seed):
        table = seen(x)
        w = np.zeros(table.shape[1])
        for _ in range(25):
            p = chance(table @ w)
            self.bend = (table * (p * (1 - p))[:, None]).T @ table + self.hold * np.eye(len(w))
            step = np.linalg.solve(self.bend, table.T @ (p - y) + self.hold * w)
            w = w - step
            if np.abs(step).max() < 1e-9:
                break
        self.w = w

    def says(self, x):
        return chance(seen(x) @ self.w)

    def voices(self, x, count, rng):
        """What it would say with other weights that fit the answers nearly as well."""
        root = np.linalg.cholesky(np.linalg.inv(self.bend))
        return chance(seen(x) @ (self.w[:, None] + root @ rng.normal(size=(len(self.w), count))))


class Net:
    """A small network. It is sure of itself also where it has never been."""

    def __init__(self, x, y, seed):
        self.x, self.y = x, y
        self.net = self._learned(seed)

    def _learned(self, seed):
        net = Flat((2, 16, 1), np.random.default_rng([seed, 51]), steep=1.5, last=1.0)
        adam = Steps(len(net.w), 0.05)
        for _ in range(150):
            through = net.through(self.x)
            pull = (chance(through[-1][:, 0]) - self.y)[:, None] / len(self.x)
            net.w = net.w + adam.step(net.slopes(through, pull) + 1e-4 * net.w)
        return net

    def says(self, x):
        return chance(self.net(x)[:, 0])

    def voices(self, x, count, rng):
        return np.column_stack([chance(self._learned(k)(x)[:, 0]) for k in range(1, 6)])


LEARNERS = {"hills": Hills, "net": Net}


def in_doubt(p):
    """How many bits are missing."""
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def wish(way, model, x, asked, rng, tell=None):
    """How much the learner wants to know each point."""
    if way == "chance" or (way == "mixed" and len(asked) % 4 == 0):
        return rng.random(len(x))
    if way == "far":
        return ((x[:, None] - x[asked]) ** 2).sum(axis=2).min(axis=1)
    if way == "voices":
        # Doubt that all voices share is in the thing itself. What counts is where they differ.
        each = model.voices(x, 24, rng)
        if tell is not None:
            tell.append(each)
        return in_doubt(each.mean(axis=1)) - in_doubt(each).mean(axis=1)
    return in_doubt(model.says(x))


def world(name, seed, own=None):
    if own:
        (x, y), held = own.classes(), own.held(seed)
        rng = np.random.default_rng([seed, 52])
        some = rng.permutation(np.flatnonzero(~held))[:POINTS]
        first = [int(rng.choice(np.flatnonzero(y[some] == k))) for k in (0, 1)]
        return x[some], y[some], x[held], y[held], first
    rng = np.random.default_rng([seed, 52])
    x, y = GROUNDS[name](rng, POINTS)
    x = np.clip(x, -SQUARE, SQUARE)
    new_x, new_y = GROUNDS[name](rng, NEW)
    if name == "fog":
        # Where the answers are drawn by lot nobody can be right.
        clear = new_x[:, 0] <= 0.6
        new_x, new_y = new_x[clear], new_y[clear]
    # It begins with one of each kind, not from the island.
    usual = np.linalg.norm(x - ISLAND, axis=1) > 0.8 if name == "island" else np.full(POINTS, True)
    first = [int(rng.choice(np.flatnonzero((y == k) & usual))) for k in (0, 1)]
    return x, y, new_x, new_y, first


def _told(way, model, x, y, asked, after, want, tell, own, good, many):
    """Why the next point is asked: what the learner says about it, and what it is worth to it."""
    point, score = x[[after]], _score(model, x[[after]])
    p = float(model.says(point)[0])
    found = [
        *score,
        equation(
            "Its predicted probability of the blue class",
            line("p = 1/(1 + exp(-z))", p, z=score[0]["total"]["value"]),
        ),
    ]
    if own:
        pass
    elif way == "chance" or (way == "mixed" and len(asked) % 4 == 0):
        found.append(equation("Its random number is the largest", note("u", want)))
    elif way == "far":
        i = int(((x[asked] - point) ** 2).sum(axis=1).argmin())
        (a, b), (c, d) = point[0], x[asked[i]]
        away = ((x[asked] - point) ** 2).sum(axis=1).min()
        text = "d^2 = (x - a)^2 + (y - b)^2"
        lead = "Squared distance to its nearest labelled point, the largest of all"
        row = line(text, away, x=a, y=b, a=c, b=d)
        found.append(equation(lead, about(row, point[0], x[asked[i]])))
    elif way == "voices":
        each = tell[0][after]
        rows = [_bits(f"q_{k}", q, f"/{len(each)}", len(each)) for k, q in enumerate(each, 1)]
        whole, shared = in_doubt(each.mean()), in_doubt(each).mean()
        found += [
            equation(
                "Mean entropy of each model alone, in bits",
                largest(rows, 5, shared),
                total=("H_1", shared),
            ),
            equation(
                "Entropy of their mean q_0, minus that: the disagreement, the largest of all points",
                _bits("q_0", each.mean(), "", 1, "H_0 = "),
                line("B = H_0 - H_1", whole - shared, H_0=whole, H_1=shared),
            ),
        ]
    else:
        lead = "Its entropy in bits, the largest of all points"
        found.append(equation(lead, _bits("p", p, "", 1, "H = ")))
    found = [about(one, point[0]) for one in found]
    return [*found, share(round(good * many), many, "Test accuracy")]


def _bits(name, p, after="", many=1, before=""):
    p = float(np.clip(p, 1e-12, 1 - 1e-12))
    text = f"-({name}*log({name}) + (1 - {name})*log(1 - {name}))/log(2){after}"
    return line(before + text, float(in_doubt(p)) / many, **{name: p})


def _score(model, point):
    """The sum before the last sigmoid for one point."""
    if isinstance(model, Hills):
        table = seen(point)[0]
        pairs, z = zip(table, model.w, strict=True), float(table @ model.w)
        return [
            terms("Next point: sum over the Gaussian features φ", "φ_{}*w_{}", pairs, ("z", z), 6)
        ]
    hidden, z = model.net.through(point)[-2][0], float(model.net(point)[0, 0])
    weights, shift = model.net.parts()[-1]
    pairs, lead = (
        zip(hidden, weights[:, 0], strict=True),
        "Next point: output neuron of the network",
    )
    return [terms(lead, "h_{}*w_{}", pairs, ("z", z), 16, plus=line("b_0", shift[0]))]


@lru_cache(maxsize=64)
def answers(way, name, kind, count, seed, own=(), table=None):
    """After every answer: (the asked points, the learner, how much is right, how much it wants each)."""
    x, y, new_x, new_y, asked = world(name, seed, table)
    count = min(count, len(x) - 3)
    rng, out = np.random.default_rng([seed, 53]), []
    while True:
        model = LEARNERS[kind](x[asked], y[asked], seed)
        good = float(((model.says(new_x) > 0.5) == new_y).mean())
        free = np.ones(len(x), bool)
        free[asked] = False
        tell = []
        if own:
            k = len(asked) - 2
            want = -((x - np.array(own[min(k, len(own) - 1)])) ** 2).sum(axis=1)
        else:
            want = wish(way, model, x, asked, rng, tell) + 1e-9 * rng.random(len(x))
        want = np.where(free, want, -np.inf)
        after = int(want.argmax())
        model.told = _told(way, model, x, y, asked, after, want[after], tell, own, good, len(new_y))
        out.append((list(asked), model, good, after))
        if len(asked) - 2 >= (len(own) or count):
            return out
        asked = [*asked, after]


@lru_cache(maxsize=16)
def by_chance(name, kind, count, seed, table=None):
    """The middle of nine learners that ask by lot."""
    runs = [answers("chance", name, kind, count, seed + 100 + k, (), table) for k in range(9)]
    return [float(np.median([run[k][2] for run in runs])) for k in range(count + 1)]


NET = np.linspace(-SQUARE, SQUARE, 45)
MAP = np.stack(np.meshgrid(NET, NET[::-1]), axis=-1).reshape(-1, 2)


def _frames(way):
    def run(s):
        own = tuple((round(float(a), 3), round(float(b), 3)) for a, b in s.added)
        ground = "table" if of_desk(s) else s.ground
        steps = answers(way, ground, s.kind, s.count, s.seed, own, of_desk(s))
        usual = by_chance(ground, s.kind, len(steps) - 1, s.seed, of_desk(s))
        x, y, *_ = world(ground, s.seed, of_desk(s))
        at_home = np.linalg.norm(x - ISLAND, axis=1) < 0.8
        for k, (asked, model, good, after) in enumerate(steps):
            said = 2 * model.says(MAP) - 1
            free = np.ones(len(x), bool)
            free[asked] = False
            over = k == len(steps) - 1
            known = np.array(asked)
            layers = [
                cells(said.reshape(45, 45), [-SQUARE, -SQUARE, SQUARE, SQUARE], smooth=True, alpha=0.42),
                dots(x[free], "soft", size=0.75, alpha=0.75),
                dots(x[known], np.where(y[known] == 1, 0, 1), size=1.6),
            ]  # fmt: skip
            if not over:
                layers += [
                    dots(x[[after]], "ink", ring=True, size=1.7),
                    lines([[x[asked[-1]], x[after]]], "ink", width=1, dash=True, alpha=0.5),
                ]
            facts = {
                "Random sampling, median of 9 runs": f"{percent(usual[k])} accuracy",
                "Labels": f"{k + 2} of {len(x)}",
            }
            if ground == "island":
                facts["Labels from the small cluster"] = str(int(at_home[known].sum()))
            if ground == "fog":
                facts["Labels from the noisy region"] = percent(
                    float((x[known][2:, 0] > 0.6).mean()) if k else 0.0
                )
            yield Frame(
                k,
                _say(way, s, k, over, good, usual[k], int(at_home[known].sum())),
                layers,
                [
                    (percent(good), "accuracy on held-out rows" if of_desk(s) else "test accuracy" if ground != "fog" else "test accuracy outside the noisy region"),
                    (str(k), "labels requested"),
                ],
                {"test accuracy, in %": {"this strategy": 100 * good, "random sampling": 100 * usual[k]}},
                facts,
                (-SQUARE, -SQUARE, SQUARE, SQUARE),
                model.told,
            )  # fmt: skip

    return run


def _say(way, s, k, over, good, usual, home):
    if k == 0:
        return "One labelled point per class. All others are gray: their position is known, but not their label."
    if s.added:
        return (
            "You choose. The ring marks the point it would request next."
            if not over
            else "These were your labels."
        )
    if not over:
        return "The ring marks the next point to be labelled."
    if not of_desk(s) and s.ground == "island" and home == 0:
        return "It has never requested a label in the upper left. It is confident there, and wrong."
    if good > usual + 0.015:
        return "With the same number of labels it is ahead of random sampling."
    if good < usual - 0.015:
        return "Random sampling would have been better here."
    return "In the end it is about as good as random sampling."  # fmt: skip


ASKING = Lab(
    "Active learning",
    "Unlabelled points are cheap, labels are expensive. The learner sees all points but only the labels it has requested. The background shows its prediction, stronger colour means higher confidence. The ring marks the next request. Click a point to choose it yourself.",
    {
        "unsure": Method(
            "Uncertainty sampling",
            "Requests the point whose predicted probability is closest to 50 %. This is almost always near the current decision boundary.",
            _frames("unsure"),
        ),
        "voices": Method(
            "Query by committee",
            "Several models are trained on the same labels. The point on which they disagree most is requested, not the one where all are uncertain.",
            _frames("voices"),
        ),
        "far": Method(
            "Farthest point (coverage)",
            "Requests the point farthest from all labelled ones. The model’s predictions are not used.",
            _frames("far"),
        ),
        "mixed": Method(
            "Uncertainty with random exploration",
            "Every fourth request is random, in case the model is confident and wrong.",
            _frames("mixed"),
        ),
        "chance": Method(
            "Random sampling",
            "Requests a random point. The baseline.",
            _frames("chance"),
        ),
    },
    (
        Choice("ground", "Data", {"moons": "Two moons", "island": "A small separate cluster", "fog": "Noisy labels on the right"}),
        Choice("kind", "Model", {"hills": "Gaussian process", "net": "Small neural network"}),
        Dial("count", "Number of labels", 25, 3, 60, whole=True),
        Dial("seed", "Seed", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "Uncertainty sampling",
            "Labels are requested along the decision boundary, so it becomes accurate quickly. After 13 labels the test accuracy is 99 %, with random sampling 93 % (mean of 20 runs). Random sampling needs more than 25 labels to get there.",
            "unsure",
        ),
        Example(
            "A cluster that is never sampled",
            "The small cluster in the upper left is blue. The network is confident that everything on the left is orange, so it never requests a label there. In 15 of 20 runs the cluster is still missing after 25 labels. Random sampling finds it every time.",
            "unsure",
            {"ground": "island", "kind": "net"},
        ),
        Example(
            "The same with a Gaussian process",
            "Same points, same strategy, but this model is uncertain wherever it has no data. It finds the cluster in every run. The strategy is only as good as the uncertainty estimate.",
            "unsure",
            {"ground": "island"},
        ),
        Example(
            "Stuck in label noise",
            "On the right the labels are random, so the model stays uncertain there and more labels do not help. In 5 of 20 runs the network keeps requesting labels there and never learns the left side.",
            "unsure",
            {"ground": "fog", "kind": "net", "seed": 4},
        ),
        Example(
            "Committee against label noise",
            "Five networks. In the noisy region all of them are equally uncertain, so there is no disagreement. On the left they contradict each other, and labels are requested there: 95 % accuracy on average, against 88 % with random sampling.",
            "voices",
            {"ground": "fog", "kind": "net", "seed": 4},
        ),
    ),
    clicks="Click a point to request its label",
    own=True,
)  # fmt: skip
