"""Small jobs on sequences of symbols. Each has one right answer, so success can be counted.

The last one, a text of your own, has none: there the transformer guesses how the text goes on.
"""

from dataclasses import dataclass
from math import comb, perm

import numpy as np

from core.errors import InvalidInput

LETTERS = "abcdefghijkl"
ARROW = "→"
MOST_TESTS = 400


@dataclass(frozen=True)
class Batch:
    """`tokens` are (sequences, places). `asked` marks, from the second symbol on, the answer."""

    tokens: np.ndarray
    asked: np.ndarray
    names: np.ndarray  # one number for every different sequence


class Task:
    """`length` symbols are given. What has to be written behind them follows from a rule."""

    label = hint = ""
    longest = 12
    least_symbols, most_symbols = 2, len(LETTERS)
    signs = LETTERS
    unread = 0  # symbols at the end of the alphabet that are only ever written

    def __init__(self, length: int, symbols: int):
        if not 3 <= length <= self.longest:
            raise InvalidInput(f"length must be between 3 and {self.longest} for this task")
        low, high = self.least_symbols, self.most_symbols
        if not low <= symbols <= high:
            raise InvalidInput(f"symbols must be between {low} and {high} for this task")
        self.length, self.symbols = length, symbols
        self.alphabet = [*self.signs[:symbols], ARROW]
        self.places = 2 * length  # the last symbol is written, never read

    @property
    def different(self) -> int:
        """How many different sequences there are."""
        return self.symbols**self.length

    def right(self, given: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def make(self, rng, count: int) -> Batch:
        return self.batch(rng.integers(self.symbols, size=(count, self.length)))

    def batch(self, given: np.ndarray) -> Batch:
        arrow = np.full((len(given), 1), len(self.alphabet) - 1)
        tokens = np.concatenate([given, arrow, self.right(given)], axis=1)
        asked = np.zeros((len(tokens), tokens.shape[1] - 1), dtype=bool)
        asked[:, self.length :] = True
        return Batch(tokens, asked, given @ powers(self.symbols, self.length))

    def lessons(self, seed: int) -> "Lessons":
        return Lessons(self, seed)

    def examples(self, kept_back: Batch) -> list[str]:
        """Sequences to try out, none of which the transformer has seen."""
        return [
            "".join(self.alphabet[k] for k in row[: self.length]) for row in kept_back.tokens[:20]
        ]

    def read(self, text: str) -> tuple[np.ndarray, np.ndarray | None]:
        """A typed-in sequence as symbols, and the right answer if there is one."""
        given = self.spell(text)
        if len(given) != self.length:
            raise InvalidInput(f"The sequence must have {self.length} symbols, not {len(given)}")
        tokens = self.batch(given[None]).tokens[0]
        return tokens[: self.length + 1], tokens[self.length + 1 :]

    def spell(self, text: str) -> np.ndarray:
        signs = [sign for sign in text if not sign.isspace() and sign not in ",;"]
        known = self.alphabet[: self.symbols]
        for sign in signs:
            if sign not in known:
                raise InvalidInput(f"{sign!r} is not one of the symbols {' '.join(known)}")
        return np.array([known.index(sign) for sign in signs], dtype=int)


class Copy(Task):
    label = "Copy"
    hint = "Write the same symbols again."

    def right(self, given):
        return given


class Reverse(Task):
    label = "Reverse"
    hint = "Write the symbols from the last to the first."

    def right(self, given):
        return given[:, ::-1]


class Sort(Task):
    label = "Sort digits"
    hint = "Write the digits from the smallest to the largest."
    signs = "0123456789"
    most_symbols = 10

    def right(self, given):
        return np.sort(given, axis=1)


class Repeat(Task):
    """Different symbols, then one of them again: what came behind it then has to come now.

    Where the symbol stood changes every time, so counting places does not help. The transformer has
    to find the symbol again and look one place further: what is called an induction head.
    """

    label = "Go on with a pattern"
    hint = "The last symbol was there before. Go on as it did then."

    def __init__(self, length: int, symbols: int):
        super().__init__(length, symbols)
        if symbols < length:
            raise InvalidInput(f"{length} different symbols need symbols to be at least {length}")
        self.alphabet = [*self.signs[:symbols]]
        self.written = length // 2
        self.places = length + self.written

    @property
    def different(self):
        return perm(self.symbols, self.length) * (self.length - self.written)

    def make(self, rng, count):
        given = rng.random((count, self.symbols)).argsort(axis=1)[:, : self.length]
        again = rng.integers(self.length - self.written, size=count)
        return self.batch(np.concatenate([given, given[np.arange(count), again][:, None]], axis=1))

    def batch(self, given):
        """`given` ends with the symbol that comes again."""
        again = (given[:, :-1] == given[:, -1:]).argmax(axis=1)
        behind = again[:, None] + 1 + np.arange(self.written)
        tokens = np.concatenate([given, np.take_along_axis(given, behind, axis=1)], axis=1)
        asked = np.zeros((len(tokens), self.places), dtype=bool)
        asked[:, self.length :] = True
        return Batch(tokens, asked, given @ powers(self.symbols, self.length + 1))

    def examples(self, kept_back):
        end = self.length + 1
        return ["".join(self.alphabet[k] for k in row[:end]) for row in kept_back.tokens[:20]]

    def read(self, text):
        given = self.spell(text)
        first, last = given[:-1].tolist(), self.length - self.written
        if len(given) != self.length + 1 or len(set(first)) != self.length:
            raise InvalidInput(
                f"The sequence must have {self.length} different symbols and then one of them again"
            )
        if given[-1] not in first[:last]:
            raise InvalidInput(f"The last symbol must be one of the first {last}")
        tokens = self.batch(given[None]).tokens[0]
        return given, tokens[self.length + 1 :]


class Brackets(Task):
    label = "Count brackets"
    hint = "Write how many brackets are still open."
    signs = "()"
    least_symbols = most_symbols = 2
    longest = 16

    def __init__(self, length: int, _symbols: int = 2):
        super().__init__(length, 2)
        self.alphabet = ["(", ")", "=", *map(str, range(length + 1))]
        self.unread = length + 1
        self.places = length + 1

    @property
    def different(self):
        return comb(self.length, self.length // 2)

    def make(self, rng, count):
        close = rng.random((count, self.length)) < 0.5
        open_now = np.zeros(count, dtype=int)
        for k in range(self.length):
            close[:, k] &= open_now > 0
            open_now += np.where(close[:, k], -1, 1)
        return self.batch(close.astype(int))

    def batch(self, given):
        open_now = np.cumsum(1 - 2 * given, axis=1)
        if (open_now < 0).any():
            raise InvalidInput("This closes a bracket that was never opened")
        equals = np.full((len(given), 1), 2)
        tokens = np.concatenate([given, equals, 3 + open_now[:, -1:]], axis=1)
        asked = np.zeros((len(tokens), self.length + 1), dtype=bool)
        asked[:, -1] = True
        return Batch(tokens, asked, given @ powers(2, self.length))


class Text:
    """Guess every next character of a text. The last fifth of the text is kept back."""

    label = "Your own text"
    hint = "Guess how the text goes on, one character at a time."
    shortest, longest = 8, 32
    least_text, most_text, most_characters = 200, 6000, 80
    unread = 0

    def __init__(self, length: int, text: str):
        if not self.shortest <= length <= self.longest:
            raise InvalidInput(
                f"length must be between {self.shortest} and {self.longest} for a text"
            )
        text = " ".join(text.split())
        if not self.least_text <= len(text) <= self.most_text:
            raise InvalidInput(
                f"The text must have {self.least_text} to {self.most_text} characters"
            )
        self.alphabet = sorted(set(text))
        if len(self.alphabet) > self.most_characters:
            raise InvalidInput(
                f"The text has more than {self.most_characters} different characters"
            )
        self.length = self.places = length
        known = {sign: k for k, sign in enumerate(self.alphabet)}
        numbers = np.array([known[sign] for sign in text])
        cut = len(numbers) - max(len(numbers) // 5, length + 1)
        self._seen, end = numbers[:cut], numbers[cut:]
        starts = np.arange(0, len(end) - length, length)[:MOST_TESTS]
        self.kept_back = self._windows(end, starts)

    def lessons(self, _seed: int) -> "Text":
        return self

    def draw(self, rng, count: int) -> Batch:
        return self._windows(self._seen, rng.integers(len(self._seen) - self.length, size=count))

    def _windows(self, numbers, starts):
        tokens = numbers[starts[:, None] + np.arange(self.length + 1)]
        return Batch(tokens, np.ones((len(tokens), self.length), dtype=bool), starts)

    def examples(self, kept_back: Batch) -> list[str]:
        half = self.length // 2
        return ["".join(self.alphabet[k] for k in row[:half]) for row in kept_back.tokens[:20]]

    def read(self, text: str) -> tuple[np.ndarray, None]:
        if not 1 <= len(text) <= self.length:
            raise InvalidInput(f"The beginning must have 1 to {self.length} characters")
        for sign in text:
            if sign not in self.alphabet:
                raise InvalidInput(f"The character {sign!r} does not occur in the text")
        return np.array([self.alphabet.index(sign) for sign in text]), None


def powers(base: int, count: int) -> np.ndarray:
    """1, base, base², ... with 8 bytes, which are not the usual ones in a browser."""
    return np.int64(base) ** np.arange(count, dtype=np.int64)


TASKS = {
    "reverse": Reverse,
    "copy": Copy,
    "sort": Sort,
    "repeat": Repeat,
    "brackets": Brackets,
    "text": Text,
}


class Lessons:
    """Sequences to learn from, and others that are kept back until the end."""

    def __init__(self, task: Task, seed: int):
        self.task = task
        if task.different < 20:
            raise InvalidInput("There are too few different sequences: take longer ones")
        wanted = min(MOST_TESTS, task.different // 5)
        rng = np.random.default_rng([seed, 1])
        parts, names = [], np.empty(0, dtype=np.int64)
        while len(names) < wanted:
            parts.append(task.make(rng, 2 * wanted))
            names = np.unique(np.concatenate([part.names for part in parts]))
        whole = Batch(
            *(np.concatenate(column) for column in zip(*map(_columns, parts), strict=True))
        )
        _, first = np.unique(whole.names, return_index=True)
        rows = np.sort(first)[:wanted]
        self.kept_back = _rows(whole, rows)
        self._names = np.sort(self.kept_back.names)

    def draw(self, rng, count: int) -> Batch:
        """Sequences that are not among the ones kept back."""
        parts, have = [], 0
        while have < count:
            drawn = self.task.make(rng, count + count // 2)
            place = np.searchsorted(self._names, drawn.names) % len(self._names)
            fresh = _rows(drawn, np.flatnonzero(self._names[place] != drawn.names))
            parts.append(fresh)
            have += len(fresh.tokens)
        whole = (
            np.concatenate(column)[:count] for column in zip(*map(_columns, parts), strict=True)
        )
        return Batch(*whole)


def _columns(batch: Batch):
    return batch.tokens, batch.asked, batch.names


def _rows(batch: Batch, rows) -> Batch:
    return Batch(*(column[rows] for column in _columns(batch)))
