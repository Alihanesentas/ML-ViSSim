from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class Dataset:
    """One feature and one target, both of shape (n,). The arrays cannot be written to."""

    id: str
    name: str
    x: np.ndarray
    y: np.ndarray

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
