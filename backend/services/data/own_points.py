"""Points of two classes that somebody drew or has in a table."""

import numpy as np

from core.errors import InvalidInput
from services.data.plane_data import Points
from services.data.table import Table

MOST = 2000
FEWEST = 5  # points of each class
HELD_BACK = 0.3
EDGE = 1.5  # a table is scaled to lie between -EDGE and EDGE
REACH = 1.8  # the pictures end there


def own_points(given) -> Points:
    """Points as {"x": [[x1, x2], ...], "y": [0, 1, ...]}."""
    try:
        x, y = np.array(given["x"], dtype=float), np.array(given["y"], dtype=float)
    except (KeyError, TypeError, ValueError, OverflowError):
        raise InvalidInput("points needs a list x of pairs and a list y of 0 and 1") from None
    if x.size == 0:
        x = x.reshape(0, 2)
    if x.ndim != 2 or x.shape[1] != 2 or y.shape != (len(x),) or not np.isin(y, (0, 1)).all():
        raise InvalidInput("points needs a list x of pairs and a list y of 0 and 1")
    if len(x) > MOST:
        raise InvalidInput(f"There can be at most {MOST} points")
    if not (np.abs(x) <= REACH).all():
        raise InvalidInput(f"Both numbers of a point have to lie between -{REACH} and {REACH}")
    if min((y == 0).sum(), (y == 1).sum()) < FEWEST:
        raise InvalidInput(f"There have to be at least {FEWEST} points of each colour")
    return Points(x, y)


def part(points: Points, seed: int) -> tuple[Points, Points]:
    """The points to learn from and those kept aside, with the same share of each class."""
    rng, new = np.random.default_rng(seed), np.zeros(points.y.size, bool)
    for side in (0, 1):
        rows = rng.permutation(np.flatnonzero(points.y == side))
        new[rows[: max(1, round(HELD_BACK * rows.size))]] = True
    return Points(points.x[~new], points.y[~new]), Points(points.x[new], points.y[new])


def read_points(content: str, x1: str | None, x2: str | None, label: str | None) -> dict:
    """Two columns with numbers and one with two different values make points of a table."""
    table = Table(content)
    count = max(len(row) for row in table.rows)
    names = table.header if table.named else []
    names = [names[k] if k < len(names) and names[k] else f"Column {k + 1}" for k in range(count)]
    if len(set(names)) < count:
        raise InvalidInput("Two columns of the table have the same name")
    cells = [[row[k].strip() if k < len(row) else "" for row in table.rows] for k in range(count)]
    filled = [[cell for cell in column if cell] for column in cells]
    numbers = [
        name
        for name, column in zip(names, filled, strict=True)
        if len(set(column)) > 1 and all(table.number(cell) is not None for cell in column)
    ]
    classes = [name for name, column in zip(names, filled, strict=True) if len(set(column)) == 2]
    if not classes:
        raise InvalidInput("No column has exactly two different values to be the two classes")
    label = _chosen(label, classes, classes[-1])
    free = [name for name in numbers if name != label]
    if len(free) < 2:
        raise InvalidInput("The table needs two more columns that hold only numbers")
    x1 = _chosen(x1, free, free[0])
    x2 = _chosen(x2, free, next(name for name in free if name != x1))
    if x1 == x2:
        raise InvalidInput("x1 and x2 need two different columns")
    a, b, side = (cells[names.index(name)] for name in (x1, x2, label))
    rows = [k for k in range(len(a)) if a[k] and b[k] and side[k]]
    kinds = sorted({side[k] for k in rows}, key=lambda cell: (table.number(cell) or 0, cell))
    if len(kinds) < 2:
        raise InvalidInput("Only one class is left in the rows without empty cells")
    if len(rows) > MOST:
        rows = sorted(np.random.default_rng(0).choice(rows, MOST, replace=False).tolist())
    x = np.array([[table.number(a[k]), table.number(b[k])] for k in rows])
    low, high = x.min(axis=0), x.max(axis=0)
    if not (high > low).all():
        raise InvalidInput("A column has the same number in every row")
    x = (x - low) / (high - low) * 2 * EDGE - EDGE
    return {
        "numbers": numbers,
        "classes": classes,
        "chosen": {"x1": x1, "x2": x2, "label": label},
        "names": kinds,
        "rows": len(table.rows),
        "points": {"x": x.round(4).tolist(), "y": [int(side[k] == kinds[1]) for k in rows]},
    }


def _chosen(name: str | None, names: list[str], usual: str) -> str:
    return name if name in names else usual
