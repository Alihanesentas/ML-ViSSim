"""A small transformer that guesses the next symbol, with its slopes worked out by hand.

Every layer first lets the places look back at each other (attention) and then, if wanted, thinks
about every place on its own (a small network). What a part finds out is added to what was known.
"""

from dataclasses import dataclass

import numpy as np

SMALLEST = 1e-5  # keeps the evening-out of a row of equal numbers from dividing by zero


@dataclass(frozen=True)
class Shape:
    """What decides how many numbers a transformer has."""

    symbols: int
    places: int
    layers: int = 2
    heads: int = 2
    width: int = 32
    network: bool = True
    positions: bool = True

    @property
    def head_width(self) -> int:
        return max(1, self.width // self.heads)


@dataclass
class Reading:
    """One pass over (sequences, places) symbols, with all that the way back needs."""

    logits: np.ndarray
    attention: list[np.ndarray]  # for every layer: (sequences, heads, reading place, place read)
    kept: list


class Transformer:
    """All numbers lie in one long list: a training is a path through one space."""

    def __init__(self, shape: Shape):
        self.shape = shape
        d, inner = shape.width, shape.heads * shape.head_width
        names = {"symbols": (shape.symbols, d)}
        if shape.positions:
            names["places"] = (shape.places, d)
        for k in range(shape.layers):
            names |= {f"even {k}": (2, d), f"ask {k}": (d, 3 * inner), f"tell {k}": (inner, d)}
            if shape.network:
                names |= {
                    f"even network {k}": (2, d),
                    f"in {k}": (d + 1, 4 * d),
                    f"out {k}": (4 * d + 1, d),
                }
        names |= {"even end": (2, d), "read": (d, shape.symbols)}
        self._cuts, at = {}, 0
        for name, size in names.items():
            self._cuts[name] = (slice(at, at + size[0] * size[1]), size)
            at += size[0] * size[1]
        self.count = at

    def parts(self, numbers: np.ndarray) -> dict[str, np.ndarray]:
        """Every table by its name, as a view into the list."""
        return {name: numbers[cut].reshape(size) for name, (cut, size) in self._cuts.items()}

    def begin(self, rng) -> np.ndarray:
        numbers = np.zeros(self.count)
        for name, table in self.parts(numbers).items():
            if name.startswith("even"):
                table[0] = 1.0
            elif name.startswith(("in ", "out ")):
                table[:-1] = rng.normal(size=table[:-1].shape) * np.sqrt(1 / (table.shape[0] - 1))
            else:
                table[:] = rng.normal(size=table.shape) * np.sqrt(1 / self.shape.width)
        return numbers

    def read(self, numbers: np.ndarray, tokens: np.ndarray, heads=None) -> Reading:
        """Logits of the symbol after each place. `heads` (layers, heads) weighs them, 0 is off."""
        shape, tables = self.shape, self.parts(numbers)
        rows, length = tokens.shape
        x = tables["symbols"][tokens]
        if shape.positions:
            x = x + tables["places"][:length]
        ahead = np.triu(np.ones((length, length), dtype=bool), 1)
        found, kept = [], []
        for k in range(shape.layers):
            even, evened = _even(x, tables[f"even {k}"])
            asked = (even @ tables[f"ask {k}"]).reshape(rows, length, 3, shape.heads, -1)
            query, key, value = asked.transpose(2, 0, 3, 1, 4)
            fit = query @ key.swapaxes(-1, -2) / np.sqrt(shape.head_width, dtype=x.dtype)
            weights = _shares(np.where(ahead, -np.inf, fit))
            told = (weights @ value).transpose(0, 2, 1, 3)
            if heads is not None:
                told = told * np.asarray(heads, dtype=x.dtype)[k][:, None]
            told = told.reshape(rows, length, -1)
            x = x + told @ tables[f"tell {k}"]
            found.append(weights)
            kept.append((even, evened, query, key, value, told))
            if shape.network:
                even, evened = _even(x, tables[f"even network {k}"])
                table, back = tables[f"in {k}"], tables[f"out {k}"]
                inner = np.maximum(even @ table[:-1] + table[-1], 0)
                x = x + inner @ back[:-1] + back[-1]
                kept.append((even, evened, inner))
        even, evened = _even(x, tables["even end"])
        kept.append((even, evened))
        return Reading(even @ tables["read"], found, kept)

    def loss(self, numbers: np.ndarray, tokens: np.ndarray, asked: np.ndarray) -> float:
        """Mean cross-entropy of the next symbols, over the places where `asked` is true."""
        logits = self.read(numbers, tokens[:, :-1]).logits
        return float(surprise(logits, tokens[:, 1:])[asked].mean())

    def slope(self, numbers: np.ndarray, tokens: np.ndarray, asked: np.ndarray):
        """The loss, and its slope in every direction by backpropagation."""
        shape, tables = self.shape, self.parts(numbers)
        given, wanted = tokens[:, :-1], tokens[:, 1:]
        reading = self.read(numbers, given)
        rows, length = given.shape
        loss = float(surprise(reading.logits, wanted)[asked].mean())
        slope = np.zeros(self.count, dtype=numbers.dtype)
        into = self.parts(slope)
        back = _shares(reading.logits)
        np.put_along_axis(
            back, wanted[..., None], np.take_along_axis(back, wanted[..., None], -1) - 1, -1
        )
        back *= (asked / asked.sum())[..., None].astype(numbers.dtype)
        kept = reading.kept
        even, evened = kept.pop()
        into["read"][:] = _summed(even, back)
        back = _even_back(back @ tables["read"].T, evened, tables["even end"], into["even end"])
        for k in reversed(range(shape.layers)):
            if shape.network:
                even, evened, inner = kept.pop()
                table, out = into[f"in {k}"], into[f"out {k}"]
                out[:-1], out[-1] = _summed(inner, back), back.sum((0, 1))
                through = (back @ tables[f"out {k}"][:-1].T) * (inner > 0)
                table[:-1], table[-1] = _summed(even, through), through.sum((0, 1))
                name = f"even network {k}"
                back = back + _even_back(
                    through @ tables[f"in {k}"][:-1].T, evened, tables[name], into[name]
                )
            even, evened, query, key, value, told = kept.pop()
            weights = reading.attention[k]
            into[f"tell {k}"][:] = _summed(told, back)
            through = (back @ tables[f"tell {k}"].T).reshape(rows, length, shape.heads, -1)
            through = through.transpose(0, 2, 1, 3)
            to_value = weights.swapaxes(-1, -2) @ through
            to_weights = through @ value.swapaxes(-1, -2)
            to_fit = weights * (to_weights - (weights * to_weights).sum(-1, keepdims=True))
            to_fit /= np.sqrt(shape.head_width, dtype=numbers.dtype)
            to_query, to_key = to_fit @ key, to_fit.swapaxes(-1, -2) @ query
            asked_back = np.stack([to_query, to_key, to_value]).transpose(1, 3, 0, 2, 4)
            asked_back = asked_back.reshape(rows, length, -1)
            into[f"ask {k}"][:] = _summed(even, asked_back)
            name = f"even {k}"
            back = back + _even_back(
                asked_back @ tables[f"ask {k}"].T, evened, tables[name], into[name]
            )
        if shape.positions:
            into["places"][:length] = back.sum(axis=0)
        flat = given.ravel()
        gathered = np.zeros((shape.symbols, flat.size), dtype=numbers.dtype)
        gathered[flat, np.arange(flat.size)] = 1
        into["symbols"][:] = gathered @ back.reshape(flat.size, -1)
        return loss, slope


def surprise(logits: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """Minus the logarithm of the chance that was given to the symbol that came."""
    most = logits.max(axis=-1, keepdims=True)
    total = most[..., 0] + np.log(np.exp(logits - most).sum(axis=-1))
    return total - np.take_along_axis(logits, wanted[..., None], axis=-1)[..., 0]


def _shares(fit: np.ndarray) -> np.ndarray:
    """Softmax: positive shares with the sum 1."""
    grown = np.exp(fit - fit.max(axis=-1, keepdims=True))
    return grown / grown.sum(axis=-1, keepdims=True)


def _even(x: np.ndarray, table: np.ndarray):
    """Layer norm: every place gets mean 0 and spread 1, then a learned stretch and shift."""
    away = x - x.mean(axis=-1, keepdims=True)
    size = np.sqrt((away**2).mean(axis=-1, keepdims=True) + SMALLEST)
    plain = away / size
    return plain * table[0] + table[1], (plain, size)


def _even_back(back: np.ndarray, evened, table: np.ndarray, into: np.ndarray) -> np.ndarray:
    plain, size = evened
    into[0], into[1] = (back * plain).sum((0, 1)), back.sum((0, 1))
    back = back * table[0]
    back = back - back.mean(axis=-1, keepdims=True) - plain * (back * plain).mean(-1, keepdims=True)
    return back / size


def _summed(given: np.ndarray, back: np.ndarray) -> np.ndarray:
    """The slope of a table that all places of all sequences share."""
    return given.reshape(-1, given.shape[-1]).T @ back.reshape(-1, back.shape[-1])
