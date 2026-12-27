"""Letters, digits and a few signs as strokes of a pen, on a field 4 wide and 6 high."""

import numpy as np

from core.errors import InvalidInput

GAP = 2.2  # between two letters
MOST_LETTERS = 8


def line(corners: str) -> list:
    """Straight strokes from corner to corner, every corner written as two digits."""
    return [(int(x), int(y)) for x, y in zip(corners[::2], corners[1::2], strict=True)]


def arc(x: float, y: float, wide: float, high: float, begin: float, end: float) -> list:
    """A part of an ellipse around (x, y), between two angles in degrees."""
    angle = np.radians(np.linspace(begin, end, 60))
    return list(
        zip((x + wide * np.cos(angle)).tolist(), (y + high * np.sin(angle)).tolist(), strict=True)
    )


STEM = line("0006")
UPPER = line("0626") + arc(2, 4.5, 2, 1.5, 90, -90) + line("03")
LOWER = arc(2, 1.5, 2, 1.5, 90, -90)
OVAL = arc(2, 3, 2, 3, 0, 360)
LETTERS = {
    "A": [line("002640"), line("1333")],
    "B": [STEM, line("0626") + arc(2, 4.5, 1.6, 1.5, 90, -90) + line("03"), LOWER + line("00")],
    "C": [arc(2.2, 3, 2.2, 3, 45, 315)],
    "D": [STEM, line("06") + arc(1, 3, 3, 3, 90, -90) + line("00")],
    "E": [line("46060040"), line("0333")],
    "F": [line("460600"), line("0333")],
    "G": [arc(2.1, 3, 2.1, 3, 45, 340) + line("4323")],
    "H": [STEM, line("4046"), line("0343")],
    "I": [line("2026")],
    "J": [line("46") + arc(2, 2, 2, 2, 0, -180)],
    "K": [STEM, line("460340")],
    "L": [line("060040")],
    "M": [line("0006234640")],
    "N": [line("00064046")],
    "O": [OVAL],
    "P": [STEM, UPPER],
    "Q": [OVAL, line("3240")],
    "R": [STEM, UPPER, line("2340")],
    "S": [arc(2, 4.5, 1.9, 1.5, 30, 270) + arc(2, 1.5, 1.9, 1.5, 90, -150)],
    "T": [line("0646"), line("2620")],
    "U": [line("06") + arc(2, 2, 2, 2, 180, 360) + line("46")],
    "V": [line("062046")],
    "W": [line("0610233046")],
    "X": [line("0640"), line("0046")],
    "Y": [line("062346"), line("2320")],
    "Z": [line("06460040")],
    "0": [arc(2, 3, 1.6, 3, 0, 360)],
    "1": [line("152620"), line("1030")],
    "2": [arc(2, 4.2, 1.9, 1.8, 170, -35) + line("0040")],
    "3": [arc(1.9, 4.5, 1.8, 1.5, 150, -90) + arc(1.9, 1.5, 2, 1.5, 90, -150)],
    "4": [line("30360141")],
    "5": [line("460604") + arc(1.9, 1.95, 2, 1.95, 120, -150)],
    "6": [arc(2, 1.8, 2, 1.8, 0, 360), arc(4, 1.8, 4, 4.2, 180, 100)],
    "7": [line("064610")],
    "8": [arc(2, 4.5, 1.6, 1.5, 0, 360), arc(2, 1.5, 2, 1.5, 0, 360)],
    "9": [arc(2, 4.2, 2, 1.8, 0, 360), arc(0, 4.2, 4, 4.2, 0, -80)],
    "+": [line("0343"), line("2521")],
    "-": [line("0343")],
    "!": [line("2622"), line("2020")],
    "?": [arc(2, 4.4, 1.8, 1.6, 170, -60) + line("22"), line("2020")],
    ".": [line("2020")],
    " ": [],
}


def write(text: str) -> list[np.ndarray]:
    """The strokes of a line of text, one letter behind the other."""
    text = text.strip().upper()
    if not text or len(text) > MOST_LETTERS or not set(text) <= set(LETTERS):
        raise InvalidInput(
            f"text must hold 1 to {MOST_LETTERS} letters from A to Z, digits or + - . ! ?"
        )
    return [
        np.array(stroke, dtype=float) + (place * (4 + GAP), 0)
        for place, letter in enumerate(text)
        for stroke in LETTERS[letter]
    ]
