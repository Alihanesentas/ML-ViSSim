"""Real handwritten digits, for the labs that learn from pictures."""

from functools import lru_cache
from pathlib import Path

import numpy as np

SIDE = 8
FILE = Path(__file__).parent.parent / "services" / "data" / "digits.npz"


@lru_cache(maxsize=1)
def pictures():
    """1797 digits of 8 x 8 dots, written by 13 people (UCI). Values from 0 to 1.

    They are those of scikit-learn, in a file of their own: without a server its package is large.
    """
    with np.load(FILE) as kept:
        dots, digit = kept["dots"].astype(float), kept["digit"].astype(int)
    order = np.random.default_rng(0).permutation(len(digit))
    return dots[order] / 16, digit[order]
