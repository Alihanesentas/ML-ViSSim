"""A table with holes, filled by finding a few numbers for every row and column."""

import numpy as np

from core.errors import InvalidInput
from labs.lab import Dial, Example, Frame, Lab, Method, cells, number, shown, words

ROWS, COLUMNS = 18, 24
BOX = (0, -0.3, 10, 6.9)


def make(s):
    """The whole table, what is known of it (True), and the known values with their noise."""
    rng = np.random.default_rng(s.data_seed)
    whole = rng.normal(size=(ROWS, s.tastes)) @ rng.normal(size=(s.tastes, COLUMNS))
    whole /= np.abs(whole).max()
    known = rng.random(whole.shape) < s.known
    if not known.any() or known.all():
        raise InvalidInput("Some places must be known, and some must not")
    return whole, known, whole + s.noise * rng.normal(size=whole.shape)


def _frames(s, steps):
    whole, known, seen = make(s)
    average = np.full(whole.shape, seen[known].mean())
    idle = float(np.sqrt(np.mean((average - whole)[~known] ** 2)))
    labels = words(
        [[2.4, 6.7], [7.6, 6.7], [2.4, 2.95], [7.6, 2.95]],
        ["what is known", "what the method fills in", "the whole truth", "where it is wrong"],
        color="soft",
    )
    still = [
        cells(np.where(known, seen, 0), [0.1, 3.3, 4.75, 6.5], alpha=1),
        cells(whole, [0.1, -0.2, 4.75, 2.75], alpha=1),
        labels,
    ]
    for step, say, rows, columns in steps(known, seen):
        guess = rows @ columns.T
        inside = float(np.sqrt(np.mean((guess - seen)[known] ** 2)))
        outside = float(np.sqrt(np.mean((guess - whole)[~known] ** 2)))
        yield Frame(
            step,
            say,
            [
                *still,
                cells(guess, [5.25, 3.3, 9.9, 6.5], alpha=1),
                cells(guess - whole, [5.25, -0.2, 9.9, 2.75], alpha=1),
            ],
            [(number(outside), "error in the holes"), (number(inside), "error at known places")],
            {
                "error": {
                    "in the holes": outside,
                    "at known places": inside,
                    "always the average": idle,
                }
            },
            {
                "Known": f"{known.sum()} of {known.size}",
                "Numbers found": str(rows.size + columns.size),
            },
            BOX,
        )


def _begin(s):
    rng = np.random.default_rng(s.seed)
    return 0.3 * rng.normal(size=(ROWS, s.numbers)), 0.3 * rng.normal(size=(COLUMNS, s.numbers))


def alternating(s):
    """Solves all rows exactly while the columns stand still, then the other way round."""

    def solve(other, known, seen):
        price = (s.price + 1e-9) * np.eye(s.numbers)
        return np.stack(
            [
                np.linalg.solve(other[k].T @ other[k] + price, other[k].T @ v[k])
                for k, v in zip(known, seen, strict=True)
            ]
        )

    def steps(known, seen):
        rows, columns = _begin(s)
        yield 0, "Every row and every column gets a few numbers by chance.", rows, columns
        for step in range(1, 2 * s.rounds + 1):
            if step % 2:
                rows = solve(columns, known, seen)
            else:
                columns = solve(rows, known.T, seen.T)
            yield (
                step,
                f"The {'columns' if step % 2 else 'rows'} stand still, and the best numbers for all {'rows' if step % 2 else 'columns'} are solved exactly.",
                rows,
                columns,
            )

    yield from _frames(s, steps)


def one_by_one(s):
    """Stochastic gradient descent over the known places."""

    def steps(known, seen):
        rows, columns = _begin(s)
        rng, places = np.random.default_rng(s.seed + 1), np.argwhere(known)
        # Every place carries its share of the price of its row and its column.
        in_row, in_column = known.sum(axis=1), known.sum(axis=0)
        keep = shown(s.epochs, 60)
        for epoch in range(s.epochs + 1):
            if epoch in keep:
                yield (
                    epoch,
                    "It looks at one known place after the other and moves the numbers of its row and its column a little.",
                    rows.copy(),
                    columns.copy(),
                )
            for i, j in places[rng.permutation(len(places))] if epoch < s.epochs else ():
                missed = seen[i, j] - rows[i] @ columns[j]
                row = rows[i].copy()
                rows[i] += s.rate * (missed * columns[j] - s.price * row / in_row[i])
                columns[j] += s.rate * (missed * row - s.price * columns[j] / in_column[j])

    yield from _frames(s, steps)


NUMBERS = Dial("numbers", "Numbers for a row and a column", 2, 1, 10, whole=True)
PRICE = Dial("price", "Price of large numbers", 0.05, 0, 2, fine=True)
SEED = Dial("seed", "Seed of the method", 1, 0, 99, whole=True)

TABLES = Lab(
    "Filling the holes",
    "Rows are people, columns are films, and most of the table is empty. A few numbers for each row and column are enough to guess the rest. This is how recommendations began.",
    {
        "alternating": Method(
            "Alternating least squares",
            "Finds the best numbers for all rows at once, then for all columns, and so on.",
            alternating,
            (NUMBERS, PRICE, Dial("rounds", "Rounds", 12, 1, 40, whole=True), SEED),
        ),
        "one_by_one": Method(
            "Stochastic gradient descent",
            "Looks at one known place at a time and corrects the two rows of numbers it was made from.",
            one_by_one,
            (
                NUMBERS,
                PRICE,
                Dial("rate", "Learning rate", 0.1, 0.005, 0.5, fine=True),
                Dial("epochs", "Times through all places", 80, 1, 200, whole=True),
                SEED,
            ),
        ),
    },
    (
        Dial("tastes", "Tastes behind the table", 2, 1, 6, whole=True),
        Dial("known", "Share that is known", 0.5, 0.05, 0.95),
        Dial("noise", "Noise", 0.03, 0, 0.5),
        Dial("data_seed", "Seed of the table", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "Two tastes behind it all",
            "The table looks wild, but only two tastes made it. A few rounds are enough to fill the holes.",
            "alternating",
        ),
        Example(
            "Too many numbers",
            "With eight numbers for each row every known place is hit exactly, and the holes are filled with nonsense.",
            "alternating",
            {"numbers": 8, "price": 0},
        ),
        Example(
            "An unlucky beginning",
            "The same table, begun with other numbers by chance. It gets caught where every step only makes the holes worse. Another seed helps.",
            "alternating",
            {"seed": 0},
        ),
        Example(
            "One place at a time",
            "The same goal in many small steps. Nothing has to be solved, so it also works for tables with millions of rows.",
            "one_by_one",
        ),
    ),
    equal=False,
    rules=False,
)
