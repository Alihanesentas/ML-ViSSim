"""Many numbers as text. In the client `bytes`, `floats` and `packed` of js/core/page.js do it."""

from base64 import b64decode, b64encode

import numpy as np

from core.errors import InvalidInput


def packed(numbers) -> str:
    """base64 of the 4-byte form of all numbers, lowest byte first."""
    return packed_bytes(np.asarray(numbers).astype("<f4"))


def packed_bytes(numbers: np.ndarray) -> str:
    return b64encode(numbers.tobytes()).decode()


def unpacked(text: str) -> np.ndarray:
    try:
        return np.frombuffer(b64decode(text, validate=True), "<f4")
    except ValueError as wrong:
        raise InvalidInput("These are no packed numbers") from wrong
