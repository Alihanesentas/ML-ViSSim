"""Words become places: whatever stands among the same words ends up close together."""

import numpy as np

from core.errors import InvalidInput
from core.told import equation, line, terms
from labs.lab import Choice, Dial, Example, Frame, Lab, Method, dots, lines, percent, shown, words

PEOPLE = {  # him and her, and what both do
    ("king", "queen"): ["wears a crown", "rules the land", "sits on a throne", "lives in a palace"],
    ("prince", "princess"): ["wears a small crown", "will rule the land", "is young and lives in a palace"],
    ("man", "woman"): ["works in the town", "drives to the office", "pays for the house"],
    ("boy", "girl"): ["is young and goes to school", "plays in the town", "is small and learns to read"],
}  # fmt: skip
LANDS = {
    ("france", "paris"): ["cheese", "french"],
    ("italy", "rome"): ["pasta", "italian"],
    ("spain", "madrid"): ["paella", "spanish"],
    ("japan", "tokyo"): ["sushi", "japanese"],
}
ANIMALS = ["cat", "dog", "horse", "cow"]
GROUPS = [
    [word for pair in PEOPLE for word in pair],
    [land for land, _ in LANDS],
    [city for _, city in LANDS],
    ANIMALS,
]
SHOWN = [word for group in GROUPS for word in group]
GROUP = np.array([k for k, group in enumerate(GROUPS) for _ in group])
# Which groups are looked at. All words are learned all the same.
VIEWS = {"people": (0,), "lands": (1, 2), "all": (0, 1, 2, 3)}
BOX = (-2.3, -2.1, 2.3, 2.1)


def sentence(rng) -> str:
    kind = rng.random()
    if kind < 0.5:
        pairs = list(PEOPLE)
        pair = pairs[rng.integers(len(pairs))]
        her = rng.integers(2)
        if rng.random() < 0.5:
            own = ["he loves his father", "she loves her mother"][her]
            other = ["his beard is long", "her dress is long"][her]
            return f"the {pair[her]} says {own if rng.random() < 0.5 else other}"
        return f"the {pair[her]} {rng.choice(PEOPLE[pair])}"
    if kind < 0.85:
        pairs = list(LANDS)
        land, city = pair = pairs[rng.integers(len(pairs))]
        food, tongue = LANDS[pair]
        said = [
            f"in {city} people eat {food}", f"in {land} people eat {food}",
            f"people in {city} speak {tongue}", f"people in {land} speak {tongue}",
            f"{city} is a big city with streets and a mayor", f"the streets of the city {city} are full",
            f"{land} is a country with mountains and a coast", f"the borders of the country {land} are long",
        ]  # fmt: skip
        return str(rng.choice(said))
    animal = rng.choice(ANIMALS)
    return str(rng.choice([f"the {animal} sleeps on the farm", f"a {animal} eats and runs around",
                           f"the farmer feeds the {animal}"]))  # fmt: skip


def read(s):
    """All words by name, and the sentences as numbers."""
    rng = np.random.default_rng(s.data_seed)
    text = [sentence(rng).split() for _ in range(s.sentences)]
    names = SHOWN + sorted({word for line in text for word in line} - set(SHOWN))
    number_of = {word: k for k, word in enumerate(names)}
    return names, [np.array([number_of[word] for word in line]) for line in text]


def pairs(text, window):
    """Every word with each of those around it, as (word, neighbour)."""
    found = [
        np.column_stack([line[max(-k, 0) : len(line) - max(k, 0)], line[max(k, 0) : len(line) + min(k, 0)]])
        for line in text
        for k in range(-window, window + 1)
        if k and abs(k) < len(line)
    ]  # fmt: skip
    return np.concatenate(found)


def _unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


def riddles():
    """man is to woman as king is to …? For all pairs of him and her, and of land and city."""
    place = {word: k for k, word in enumerate(SHOWN)}
    return np.array(
        [
            [place[word] for word in (*one, *other)]
            for kind in (PEOPLE, LANDS)
            for one in kind
            for other in kind
            if one != other
        ]
    )


RIDDLES = riddles()


def solved(vectors) -> np.ndarray:
    """Which riddles are right: the word nearest to b − a + c, without the three that were given."""
    v = _unit(vectors[: len(SHOWN)])
    a, b, c, d = RIDDLES.T
    like = (v[b] - v[a] + v[c]) @ v.T
    for given in (a, b, c):
        like[np.arange(len(like)), given] = -np.inf
    return like.argmax(axis=1) == d


def company(vectors) -> float:
    """The share of words whose nearest word is one of their own kind."""
    v = _unit(vectors[: len(SHOWN)])
    like = v @ v.T
    np.fill_diagonal(like, -np.inf)
    return float((GROUP[like.argmax(axis=1)] == GROUP).mean())


def _frames(s, steps):
    steps = list(steps)
    seen = np.flatnonzero(np.isin(GROUP, VIEWS[s.look]))
    # All steps are seen from the same side: the one that shows most of the last step.
    last = steps[-1][1][seen]
    middle = last.mean(axis=0)
    sides = np.linalg.svd(last - middle, full_matrices=False)[2][:2]
    size = np.abs((last - middle) @ sides.T).max() / 1.7
    links = [(k, k + 1) for k in range(0, len(GROUPS[0]), 2)]
    links += [(SHOWN.index(land), SHOWN.index(city)) for land, city in LANDS]
    for step, vectors, say, marks, facts, math in steps:
        at = np.clip((vectors[: len(SHOWN)] - middle) @ sides.T / max(size, 1e-9), -2.05, 2.05)
        right, near = solved(vectors), company(vectors)
        yield Frame(
            step,
            say,
            [
                lines(
                    [at[list(pair)] for pair in links if set(pair) <= set(seen.tolist())],
                    "soft",
                    alpha=0.6,
                    dash=True,
                ),
                dots(at[seen], GROUP[seen]),
                words(at[seen] + [0, 0.13], [SHOWN[k] for k in seen], color=GROUP[seen]),
            ],
            [
                (f"{right.sum()} of {len(right)}", "analogies solved (man : woman = king : ?)"),
                (percent(near), "of the words have a nearest neighbour of the same category"),
            ],
            {"right": {"riddles": float(right.mean()), "same category": near}, **marks},
            facts,
            BOX,
            [*math, *_riddle(vectors)],
        )


def _riddle(vectors):
    """The best answers to man : woman = king : ?, with the similarities they are made of."""
    v = _unit(vectors[: len(SHOWN)])
    given = [SHOWN.index(word) for word in ("man", "woman", "king")]
    a, b, c = (v @ v[k] for k in given)
    points = b - a + c
    points[given] = -np.inf
    rows = [
        line(f"b_{SHOWN[k]} - a_{SHOWN[k]} + c_{SHOWN[k]}", points[k], **{f"{n}_{SHOWN[k]}": one[k] for n, one in (("a", a), ("b", b), ("c", c))})
        for k in np.argsort(-points, kind="stable")[:4]
    ]  # fmt: skip
    lead = (
        "man : woman = king : ? Cosine similarity of each word to man (a), woman (b) and king (c)"
    )
    return [equation(lead, rows, best="max")]


def _sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -60, 60)))


def slopes(center, around, others):
    """The cost of a few examples and its slopes: near words should fit, words drawn by lot should not.

    center (rows, size), around (rows, size), others (rows, count, size)
    """
    good = (center * around).sum(axis=1)
    bad = np.einsum("ik,ijk->ij", center, others)
    cost = np.logaddexp(0, -good) + np.logaddexp(0, bad).sum(axis=1)
    pull, push = (_sigmoid(good) - 1)[:, None], _sigmoid(bad)
    return (
        float(cost.mean()),
        pull * around + np.einsum("ij,ijk->ik", push, others),
        pull * center,
        push[..., None] * center[:, None],
    )


def _fitted(center, around, others, words, bag):
    """The loss of one example: its word should fit the near one and none of those drawn at random."""
    good, bad = float(center @ around), others @ center
    word, near, wrong = words
    what = f"mean of the context of “{near}”" if bag else f"word “{word}”"
    lead = f"Last batch, example 1: {what} times the output vector of “{near}”"
    rows = [line("log(1 + exp(-s))", np.logaddexp(0, -good), s=good)]
    rows += [
        line(f"log(1 + exp(q_{i}))", np.logaddexp(0, q), **{f"q_{i}": q})
        for i, q in enumerate(bad, 1)
    ]
    return [
        terms(lead, "u_{}*v_{}", zip(center, around, strict=True), ("s", good), 6),
        equation(
            f"Its loss. The negative samples q are {', '.join(wrong)}",
            rows, total=("l", sum(one["value"] for one in rows)),
        ),
    ]  # fmt: skip


def _held(moves):
    """No word moves further than 1 at once, or a word that is met very often would fly away."""
    return moves / np.maximum(np.linalg.norm(moves, axis=1, keepdims=True), 1)


def _learn(s, bag):
    names, text = read(s)
    rng, count = np.random.default_rng(s.seed), len(names)
    into = (rng.random((count, s.size)) - 0.5) / s.size
    out = np.zeros((count, s.size))
    often = np.bincount(np.concatenate(text), minlength=count) ** 0.75
    chance = np.cumsum(often / often.sum())
    both, which = pairs(text, s.window), np.eye(count)
    if bag:
        # One example is a word and all the words around it.
        rows, target = [], []
        for row in text:
            for k, word in enumerate(row):
                near = np.concatenate(
                    [row[max(k - s.window, 0) : k], row[k + 1 : k + 1 + s.window]]
                )
                rows.append(np.append(near, np.full(2 * s.window - len(near), count)))
                target.append(word)
        rows, target = np.array(rows), np.array(target)
        # How much of every word is in the middle of the words around the gap.
        company_of = np.stack([(rows == k).sum(axis=1) for k in range(count)], axis=1)
        company_of = company_of / np.maximum(company_of.sum(axis=1, keepdims=True), 1)
    examples = len(target) if bag else len(both)

    def tell(epoch, cost, math=()):
        say = "Every word starts at a random position."
        if epoch:
            say = (
                "CBOW: the context words together predict the missing word. Words that fit the same contexts move together."
                if bag
                else "Skip-gram: every word predicts its context. Words with similar contexts move together."
            )
        return (
            epoch, into.copy(), say, {} if cost is None else {"loss per example": cost},
            {"Words": str(count), "Training pairs": f"{examples:,}", "Embedding dimensions": str(s.size)},
            math,
        )  # fmt: skip

    first = np.log(2) * (1 + s.others)
    yield tell(0, first)
    seen, batch = shown(s.epochs, 40), max(32, examples // 600)
    for epoch in range(1, s.epochs + 1):
        costs = []
        rate = s.rate * max(1 - (epoch - 1) / s.epochs, 0.05)
        for part in np.array_split(rng.permutation(examples), max(1, examples // batch)):
            wrong = np.minimum(
                np.searchsorted(chance, rng.random((len(part), s.others))), count - 1
            )
            if bag:
                right = target[part]
                center = company_of[part] @ into
            else:
                near, right = both[part].T
                center = into[near]
            last = (
                center[0].copy(),
                out[right[0]].copy(),
                out[wrong[0]].copy(),
                (part[0], right[0], wrong[0]),
            )
            cost, d_center, d_right, d_wrong = slopes(center, out[right], out[wrong])
            costs.append(cost)
            out -= _held(rate * (which[right].T @ d_right))
            out -= _held(rate * (which[wrong.ravel()].T @ d_wrong.reshape(-1, s.size)))
            if bag:
                into -= _held(rate * (company_of[part].T @ d_center))
            else:
                into -= _held(rate * (which[near].T @ d_center))
        if not np.abs(np.concatenate([into, out])).max() < 1e3:
            raise InvalidInput("Training diverged. Try a smaller learning rate.")
        if epoch in seen:
            one, right_, wrong_ = last[3]
            own = "" if bag else names[both[one][0]]
            called = own, names[right_], [names[k] for k in wrong_]
            math = _fitted(*last[:3], called, bag)
            mean = float(np.mean(costs))
            told = line("L = S/m", mean, S=float(np.sum(costs)), m=len(costs))
            math.append(equation("Loss of the epoch, mean over m batches", told))
            yield tell(epoch, mean, math)


def surprise(counts):
    """How much more often two words meet than by chance, as a logarithm, and 0 where it is less."""
    total, rows, columns = counts.sum(), counts.sum(axis=1), counts.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        value = np.log(counts * total / np.outer(rows, columns))
    return np.where(counts > 0, np.maximum(value, 0), 0)


def _counted(names, counts, table, left, strong, size):
    """The entry of the table where king stands out most, and the first number of its vector."""
    i = names.index("king")
    j = int(table[i].argmax())
    n, r, c, whole = counts[i, j], counts[i].sum(), counts[:, j].sum(), counts.sum()
    found = []
    if n:
        found.append(
            equation(
                f"Pointwise mutual information of “king” and “{names[j]}”: n times together, r and c times in all",
                line("M = max(log(n*N/(r*c)), 0)", table[i, j], n=n, N=whole, r=r, c=c),
            )
        )
    rows = [
        line(f"x_{k + 1} = u_{k + 1}*sqrt(σ_{k + 1})", left[i, k] * np.sqrt(strong[k]), **{f"u_{k + 1}": left[i, k], f"σ_{k + 1}": strong[k]})
        for k in range(min(size, 3))
    ]  # fmt: skip
    lead = (
        "Vector of “king”, first dimensions: singular vectors u and singular values σ of the table"
    )
    kept, all_ = (strong[:size] ** 2).sum(), max((strong**2).sum(), 1e-12)
    part = line("K = A/B", kept / all_, A=kept, B=all_)
    return [
        *found,
        equation(lead, rows),
        equation("Share of the table kept: squares of the kept and of all singular values", part),
    ]


def counting(s):
    names, text = read(s)

    def steps():
        total = np.zeros((len(names), len(names)))
        ends = sorted({*np.geomspace(20, len(text), 30).round().astype(int).tolist()})
        at = 0
        for step, end in enumerate(ends):
            both = pairs(text[at:end], s.window)
            np.add.at(total, tuple(both.T), 1)
            at = end
            table = surprise(total)
            left, strong, _ = np.linalg.svd(table)
            # The sign of a direction is free, so its largest number is made positive.
            sign = np.sign(left[np.abs(left).argmax(axis=0), np.arange(len(left))])
            vectors = (left * sign)[:, : s.size] * np.sqrt(strong[: s.size])
            kept = float((strong[: s.size] ** 2).sum() / max((strong**2).sum(), 1e-12))
            yield (
                step, vectors,
                f"{end} sentences read. The co-occurrences are counted, and the {s.size} largest singular vectors of the table are kept.",
                {}, {"Sentences read": str(end), "Share of the table kept": percent(kept), "Words": str(len(names))},
                _counted(names, total, table, left * sign, strong, s.size),
            )  # fmt: skip

    yield from _frames(s, steps())


COMMON = (
    Dial("epochs", "Epochs", 15, 2, 30, whole=True),
    Dial("rate", "Learning rate", 0.1, 0.005, 0.2, fine=True, most=20),
    Dial("others", "Negative samples per positive one", 5, 1, 10, whole=True),
    Dial("size", "Embedding dimensions", 16, 2, 32, whole=True),
    Dial("seed", "Seed of the method", 0, 0, 99, whole=True),
)

MEANING = Lab(
    "Word embeddings",
    "Vectors for words, learned from a small text without any definitions. The picture shows the two principal components. Dashed lines connect male and female words, and countries with their cities.",
    {
        "skip": Method(
            "word2vec (skip-gram)",
            "A word predicts the words around it and learns to distinguish them from random ones (negative sampling).",
            lambda s: _frames(s, _learn(s, False)),
            COMMON,
        ),
        "bag": Method(
            "word2vec (CBOW)",
            "The reverse: the surrounding words together predict the missing one.",
            lambda s: _frames(s, _learn(s, True)),
            COMMON,
        ),
        "counting": Method(
            "PMI and SVD",
            "No iterative training. Counts how much more often two words occur together than by chance, and reduces that table with a singular value decomposition.",
            counting,
            (Dial("size", "Embedding dimensions", 16, 2, 32, whole=True),),
        ),
    },
    (
        Choice("look", "Words in the picture", {"people": "People", "lands": "Countries and cities", "all": "All"}),
        Dial("sentences", "Sentences", 1200, 100, 2000, whole=True),
        Dial("window", "Context window", 3, 1, 5, whole=True),
        Dial("data_seed", "Seed of the text", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "king − man + woman = queen",
            "The vector from man to woman is almost the same as from king to queen. No rule for this was given. At the end all 24 analogies of this kind are solved.",
            "skip",
        ),
        Example(
            "Too little text",
            "After 100 sentences most words already have a neighbour of the same category, but few analogies are solved. Finer relations need more text.",
            "skip",
            {"sentences": 100, "look": "all"},
        ),
        Example(
            "Two dimensions",
            "Every word has only two numbers, so the picture shows everything. This is not enough for all relations between the words.",
            "skip",
            {"size": 2, "look": "all"},
        ),
        Example(
            "Counting instead of training",
            "PMI and SVD alone solve most of the analogies. word2vec implicitly factorizes the same co-occurrence table.",
            "counting",
        ),
        Example(
            "Learning rate fifty times larger",
            "The loss ends far above that of the usual rate, and less than half of the analogies are solved. With the usual rate it is all 24.",
            "skip",
            {"rate": 5},
        ),
    ),
    rules=False,
)  # fmt: skip
