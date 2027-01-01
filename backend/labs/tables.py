"""A table with holes, filled by finding a few numbers for every row and column."""

import numpy as np

from core.errors import InvalidInput
from core.outcome import held
from core.told import equation, line, terms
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
        raise InvalidInput("Some entries must be known, and some must be missing")
    return whole, known, whole + s.noise * rng.normal(size=whole.shape)


def _frames(s, steps):
    whole, known, seen = make(s)
    average = np.full(whole.shape, seen[known].mean())
    idle = float(np.sqrt(np.mean((average - whole)[~known] ** 2)))
    labels = words(
        [[2.4, 6.7], [7.6, 6.7], [2.4, 2.95], [7.6, 2.95]],
        ["known entries", "prediction", "full table", "errors"],
        color="soft",
    )
    still = [
        cells(np.where(known, seen, 0), [0.1, 3.3, 4.75, 6.5], alpha=1),
        cells(whole, [0.1, -0.2, 4.75, 2.75], alpha=1),
        labels,
    ]
    for step, say, rows, columns, how in steps(known, seen):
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
            [(number(outside), "test RMSE"), (number(inside), "training RMSE")],
            {
                "error": {
                    "missing entries (test)": outside,
                    "known entries (training)": inside,
                    "predicting the mean": idle,
                }
            },
            {
                "Known entries": f"{known.sum()} of {known.size}",
                "Parameters": str(rows.size + columns.size),
            },
            BOX,
            [*how, *_entry(rows, columns, whole, known, outside)],
        )


def _entry(rows, columns, whole, known, error):
    """The first missing entry as it is predicted, and the error over all of them."""
    i, j = np.argwhere(~known)[0]
    off = ((rows @ columns.T - whole)[~known] ** 2).sum()
    return [
        terms(
            f"Missing entry, row {i + 1}, column {j + 1}",
            "u_{}*v_{}",
            zip(rows[i], columns[j], strict=True),
            ("y", rows[i] @ columns[j]),
        ),
        equation(
            "Error over the missing entries", line("E = sqrt(S/N)", error, S=off, N=(~known).sum())
        ),
    ]


def _solved(other, known, seen, price, found, what):
    """The first of the equations that the first row, or column, has been solved from."""
    near, right = other[known[0]], seen[0][known[0]]
    left = near.T @ near + price * np.eye(near.shape[1])
    pairs = zip(left[0], found[0], strict=True)
    return [
        terms(
            f"First normal equation of {what} 1, solved for its factors c",
            "A_{}*c_{}",
            pairs,
            ("b", near[:, 0] @ right),
        )
    ]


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
        yield 0, "Every row and every column starts with a few random factors.", rows, columns, []
        for step in range(1, 2 * s.rounds + 1):
            if step % 2:
                rows = solve(columns, known, seen)
                how = _solved(columns, known, seen, s.price + 1e-9, rows, "row")
            else:
                columns = solve(rows, known.T, seen.T)
                how = _solved(rows, known.T, seen.T, s.price + 1e-9, columns, "column")
            yield (
                step,
                f"The {'columns' if step % 2 else 'rows'} are fixed, and the factors of all {'rows' if step % 2 else 'columns'} are solved by least squares.",
                rows,
                columns,
                how,
            )

    yield from _frames(s, steps)


def one_by_one(s):
    """Stochastic gradient descent over the known places."""

    def steps(known, seen):
        rows, columns = _begin(s)
        rng, places = np.random.default_rng(s.seed + 1), np.argwhere(known)
        # Every place carries its share of the price of its row and its column.
        in_row, in_column = known.sum(axis=1), known.sum(axis=0)
        keep, how = shown(s.epochs, 60), []
        for epoch in range(s.epochs + 1):
            held(np.concatenate([rows, columns]), epoch, "the largest factor", 1e6)
            if epoch in keep:
                yield (
                    epoch,
                    "For one known entry after the other, the factors of its row and its column take a small gradient step.",
                    rows.copy(),
                    columns.copy(),
                    how,
                )
            for i, j in places[rng.permutation(len(places))] if epoch < s.epochs else ():
                missed = seen[i, j] - rows[i] @ columns[j]
                row, column = rows[i].copy(), columns[j].copy()
                rows[i] += s.rate * (missed * columns[j] - s.price * row / in_row[i])
                columns[j] += s.rate * (missed * row - s.price * columns[j] / in_column[j])
            if epoch < s.epochs:
                step = {
                    "u_old": row[0],
                    "η": s.rate,
                    "e": missed,
                    "v_old": column[0],
                    "λ": s.price,
                    "n": in_row[i],
                }
                how = [
                    equation(
                        f"Last update of the epoch, first factor of row {i + 1}",
                        line("u_new = u_old + η*(e*v_old - λ*u_old/n)", rows[i][0], **step),
                    )
                ]

    yield from _frames(s, steps)


NUMBERS = Dial("numbers", "Number of factors (rank)", 2, 1, 10, whole=True)
PRICE = Dial("price", "L2 penalty", 0.05, 0, 2, fine=True, most=100)
SEED = Dial("seed", "Seed of the method", 1, 0, 99, whole=True)

TABLES = Lab(
    "Matrix factorization",
    "Rows are users, columns are films, and most ratings are missing. A few factors per row and column are enough to predict the rest. Classic recommender systems work this way.",
    {
        "alternating": Method(
            "Alternating least squares",
            "Solves for all row factors with the columns fixed, then for all column factors with the rows fixed, and repeats.",
            alternating,
            (NUMBERS, PRICE, Dial("rounds", "Iterations", 12, 1, 40, whole=True), SEED),
        ),
        "one_by_one": Method(
            "Stochastic gradient descent",
            "Takes one known entry at a time and updates the two factor vectors that predict it.",
            one_by_one,
            (
                NUMBERS,
                PRICE,
                Dial(
                    "rate",
                    "Learning rate",
                    0.1,
                    0.005,
                    0.5,
                    fine=True,
                    most=2,
                    why="beyond it the factors overflow in the first epochs",
                ),
                Dial("epochs", "Epochs", 80, 1, 200, whole=True),
                SEED,
            ),
        ),
    },
    (
        Dial("tastes", "True rank of the table", 2, 1, 6, whole=True),
        Dial("known", "Share of known entries", 0.5, 0.05, 0.95),
        Dial("noise", "Noise", 0.03, 0, 0.5, most=5),
        Dial("data_seed", "Seed of the table", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "A table of rank two",
            "The table looks random, but it was generated from two factors. A few iterations predict the missing entries.",
            "alternating",
        ),
        Example(
            "Rank too high",
            "With eight factors per row the known entries are fitted exactly, and the missing ones are predicted badly.",
            "alternating",
            {"numbers": 8, "price": 0},
        ),
        Example(
            "A bad initialization",
            "The same table with other initial factors. ALS gets stuck in a local minimum in which every iteration makes the missing entries worse. Another seed helps.",
            "alternating",
            {"seed": 0},
        ),
        Example(
            "Stochastic gradient descent",
            "The same objective in many small steps. No linear systems have to be solved, so it also scales to tables with millions of rows.",
            "one_by_one",
        ),
        Example(
            "Learning rate too large",
            "For 23 epochs the training error still looks usable. Then the updates overshoot, each one more than the one before, and the factors overflow within one epoch.",
            "one_by_one",
            {"rate": 1.8},
        ),
    ),
    equal=False,
    rules=False,
)
