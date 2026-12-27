"""Many numbers as text. In the web client `bytes` and `floats` of js/core/page.js unpack them."""

from base64 import b64encode

import numpy as np


def packed(numbers) -> str:
    """base64 of the 4-byte form of all numbers, lowest byte first."""
    return packed_bytes(np.asarray(numbers).astype("<f4"))


def packed_bytes(numbers: np.ndarray) -> str:
    return b64encode(numbers.tobytes()).decode()
