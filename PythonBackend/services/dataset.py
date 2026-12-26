from dataclasses import dataclass, replace

import numpy as np

REGRESSION = "regression"
CLASSIFICATION = "classification"


@dataclass(frozen=True)
class Scale:
    """How a stored column relates to the numbers it came from: original = shift + scale * stored"""

    shift: float = 0.0
    scale: float = 1.0


@dataclass(frozen=True, eq=False)
class Dataset:
    """One feature and one target, both of shape (n,). The arrays cannot be written to.

    In a classification dataset the target holds only 0 and 1.
    """

    id: str
    name: str
    x: np.ndarray
    y: np.ndarray
    x_scale: Scale = Scale()
    y_scale: Scale = Scale()
    # The dataset these rows were taken from, or None if they are all there is.
    source: "Dataset | None" = None

    def __post_init__(self):
        for field in ("x", "y"):
            values = np.array(getattr(self, field), dtype=np.float64)
            values.setflags(write=False)
            object.__setattr__(self, field, values)
        if self.x.ndim != 1 or self.x.shape != self.y.shape or not self.x.size:
            raise ValueError("x and y must be two lists of the same length")

    @property
    def size(self) -> int:
        return self.x.size

    @property
    def task(self) -> str:
        classes = np.isin(self.y, (0.0, 1.0)).all() and self.y.min() < self.y.max()
        return CLASSIFICATION if classes else REGRESSION

    @property
    def whole(self) -> "Dataset":
        return self.source or self

    def take(self, rows: np.ndarray) -> "Dataset":
        """A few rows as a dataset of their own, for algorithms that look at a part of the data."""
        return replace(self, x=self.x[rows], y=self.y[rows], source=self.whole)
