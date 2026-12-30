"""Makes, reads and keeps the datasets of the session. Everything stays in memory."""

import numpy as np

from core.errors import InvalidInput, NotFound
from core.expressions import Expression
from core.kept import name_of
from services.data.dataset import Dataset, Scale
from services.data.table import LARGEST, Table

MAX_DATASETS = 50

PATTERNS = {
    "line": ("Straight line", lambda x: 0.8 * x),
    "curve": ("Curve", lambda x: 1.2 * x - 0.25 * x**3),
    "wave": ("S-shape", lambda x: 1.2 * np.tanh(1.5 * x)),
    "classes": ("Two classes", lambda x: 2.5 * x - 0.5),
    # The rule comes with the request.
    "own": ("Own formula", None),
}


def rule_of(formula: str):
    """The rule somebody typed in, like `sin(2 x) + x / 2`."""
    expression = Expression(formula, "formula of the data")
    if unknown := [name for name in expression.names if name != "x"]:
        raise InvalidInput(f"The data can only depend on x, not on {', '.join(unknown)}")

    def rule(x):
        with np.errstate(all="ignore"):
            y = np.broadcast_to(np.asarray(expression({"x": x}), dtype=float), x.shape)
        if not (np.abs(y) <= LARGEST).all():
            at = x[~(np.abs(y) <= LARGEST)][0]
            raise InvalidInput(f"The formula of the data has no usable value at x = {at:.3g}")
        return y

    return rule


def standardized(values: np.ndarray) -> tuple[np.ndarray, Scale]:
    """Shift and scale to mean 0 and standard deviation 1. A constant is only shifted."""
    spread = float(values.std())
    mean = float(values.mean())
    if not spread > abs(mean) * 1e-12:
        spread = 1.0
    return (values - mean) / spread, Scale(mean, spread)


def noisy_line() -> tuple[np.ndarray, np.ndarray]:
    """What scikit-learn's make_regression(3000, 1, noise=40, bias=1, random_state=42) makes.

    Written out, so that the page does not have to load scikit-learn before it can show anything.
    """
    rng = np.random.RandomState(42)
    x = rng.standard_normal(3000)
    y = 100 * rng.uniform() * x + 1
    y += rng.normal(scale=40, size=3000)
    order = np.arange(3000)
    rng.shuffle(order)
    return x[order], y[order]


class DataService:
    def __init__(self):
        self._store: dict[str, Dataset] = {}
        self._add("default_data", "Noisy straight line", *noisy_line(), scale_y=True)

    def __iter__(self):
        return iter(list(self._store.values()))

    def get_data(self, data_id: str) -> Dataset:
        try:
            return self._store[data_id]
        except (KeyError, TypeError):
            raise NotFound(f"Unknown dataset {data_id!r}") from None

    def generate(
        self,
        pattern: str = "line",
        samples: int = 200,
        noise: float = 0.3,
        outliers: float = 0.0,
        seed: int = 0,
        name: str = "",
        formula: str = "",
    ) -> Dataset:
        """Points around a known pattern. The same seed gives the same points."""
        if pattern not in PATTERNS:
            raise InvalidInput(f"pattern must be one of {', '.join(PATTERNS)}")
        label, rule = PATTERNS[pattern]
        rule = rule or rule_of(formula)
        rng = np.random.default_rng(seed)
        x = rng.normal(size=samples)
        y = rule(x)
        if pattern == "classes":
            # More noise makes the classes overlap more.
            chance = 1 / (1 + np.exp(np.clip(-y / max(noise, 1e-3), -500, 500)))
            y = (rng.random(samples) < chance).astype(float)
            y[0], y[1] = 0.0, 1.0
        else:
            y = y + noise * rng.normal(size=samples)
            far = rng.permutation(samples)[: round(outliers * samples)]
            y[far] += rng.choice([-1, 1], far.size) * rng.uniform(4, 8, far.size)
        data_id = _id_of("synth", pattern, samples, noise, outliers, seed, name, formula)
        # The points of a typed-in formula must lie on that formula, so x stays as it is.
        return self._add(data_id, name or label, x, y, scale_x=pattern != "own")

    def load_user_data(
        self,
        content: str,
        name: str = "",
        x_column: str = "",
        y_column: str = "",
        standardize: bool = True,
    ) -> Dataset:
        """Read CSV text. Without column names the first two columns are the feature and target."""
        x, y = _read_csv(content, x_column, y_column)
        values = np.unique(y)
        classes = values.size == 2 < y.size
        if classes:
            y = (y == values[1]).astype(float)
        return self._add(
            _id_of("user", content, name, x_column, y_column, standardize),
            name or "Imported data",
            x,
            y,
            scale_x=standardize,
            scale_y=standardize and not classes,
        )

    def _add(self, data_id, name, x, y, scale_x=True, scale_y=False) -> Dataset:
        x, x_scale = standardized(x) if scale_x else (x, Scale())
        y, y_scale = standardized(y) if scale_y else (y, Scale())
        data = Dataset(data_id, name, x, y, x_scale, y_scale)
        self._store.pop(data_id, None)
        while len(self._store) >= MAX_DATASETS:
            oldest = next(i for i in self._store if i != "default_data")
            del self._store[oldest]
        self._store[data_id] = data
        return data


def _id_of(kind: str, *asked) -> str:
    """The same request always gives the same id, also in another program."""
    return f"{kind}_{name_of(asked)[:12]}"


def _read_csv(content: str, x_column: str, y_column: str) -> tuple[np.ndarray, np.ndarray]:
    table = Table(content)
    header, rows, number = table.header, table.rows, table.number
    if not table.named and (x_column or y_column):
        raise InvalidInput("The table has no column names in its first line")

    def position(column: str, otherwise: int) -> int:
        if not column:
            return otherwise
        if column not in header:
            raise InvalidInput(f"There is no column {column!r}. Found: {', '.join(header)}")
        return header.index(column)

    first, second = position(x_column, 0), position(y_column, 1)
    pairs = []
    for row in rows:
        if max(first, second) >= len(row):
            raise InvalidInput("Every row needs a number for the feature and one for the target")
        pair = number(row[first]), number(row[second])
        # A row with an empty cell is left out, a row with a word in it is a mistake worth telling.
        if not row[first].strip() or not row[second].strip():
            continue
        if None in pair:
            raise InvalidInput(f"No number in the row {', '.join(row)[:80]!r}")
        pairs.append(pair)
    if len(pairs) < 2:
        raise InvalidInput("The table needs at least two complete rows")
    x, y = np.array(pairs).T
    if np.ptp(x) == 0:
        raise InvalidInput("The feature has the same value in every row")
    return x, y
