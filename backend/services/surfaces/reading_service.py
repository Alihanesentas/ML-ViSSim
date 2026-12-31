"""Tells a person how the function they typed in was understood, and what it does."""

import numpy as np

from core.expressions import near_miss
from models.own_function import OwnFunction

WORDS = {
    "w0": "trained parameter",
    "w1": "trained parameter",
    "x": "input from the data",
    "p": "prediction",
    "y": "target from the data",
}
FORMULA_WORDS = {word: WORDS[word] for word in ("w0", "w1", "x")}
SIDE = 40


def explain_function(function: OwnFunction) -> dict:
    formula, loss = function.reading
    lines = [f"cost = {formula.written()}"]
    if loss:
        lines = [f"p = {formula.written()}", f"cost = mean of {loss.written()}"]
    used = [*formula.names, *(loss.names if loss else ())]
    means = {word: text for word, text in WORDS.items() if word in used}
    means |= dict.fromkeys(function.parameters, "parameter with a fixed value")
    translated = formula.translated | (loss.translated if loss else {})
    return {
        "lines": lines,
        "words": [{"word": word, "means": text} for word, text in means.items()],
        "translated": [{"from": a, "to": b} for a, b in translated.items()],
        "doubts": _doubts(function, used),
        "does": _does(function),
    }


def _doubts(function: OwnFunction, used: list[str]) -> list[str]:
    found = [text for name in function.parameters if (text := near_miss(name))]
    for word in ("w0", "w1"):
        if word not in used:
            found.append(f"{word} does not occur, so the cost does not change along it.")
    if function.task and "y" not in used:
        found.append("The loss does not use y, so the data has no influence.")
    places = _places(function, SIDE)
    missing = ~np.isfinite(_answers(function, places)).all(axis=0)
    if missing.any():
        w0, w1 = places[:, np.argmax(missing)]
        share = max(round(100 * missing.mean()), 1)
        found.append(
            f"It has no value at about {share} % of the points shown, for example at w0 = "
            f"{w0:.3g}, w1 = {w1:.3g}."
        )
    return found


def _does(function: OwnFunction) -> list[str]:
    found = ["This is the cost itself. No data is needed. Use x to predict y instead."]
    if function.task:
        found = ["This is a prediction of y from x."]
    rng = np.random.default_rng(0)
    places = _places(function, 9) / 2
    a, b = places, places[:, rng.permutation(places.shape[1])]
    at = {"a": a, "b": b, "sum": a + b, "zero": 0 * a, "other side": -a}
    values = {name: _answers(function, places) for name, places in at.items()}
    if not all(np.isfinite(value).all() for value in values.values()):
        return found
    size = 1e-9 * max(np.abs(value).max() for value in values.values())
    if np.ptp(values["a"], axis=1).max() <= size:
        return [*found, "It is constant over the whole range shown."]
    if function.task:
        bent = values["a"] + values["b"] - values["sum"] - values["zero"]
        if np.abs(bent).max() <= size:
            found.append("w0 and w1 enter linearly: with squared error the cost is convex.")
    if np.abs(values["a"] - values["other side"]).max() <= size:
        found.append(
            "Symmetric: changing the signs of w0 and w1 together leaves the cost unchanged."
        )
    return found


def _places(function: OwnFunction, side: int) -> np.ndarray:
    """Places all over the range that is shown, shape (2, places)."""
    window = function.window
    axes = (np.linspace(a, b, side) for a, b in zip(window.low, window.high, strict=True))
    return np.stack([axis.ravel() for axis in np.meshgrid(*axes)])


def _answers(function: OwnFunction, places: np.ndarray) -> np.ndarray:
    """What the function gives there, for some values of the feature: (features, places)."""
    formula, _ = function.reading
    x = np.linspace(-2.1, 1.9, 9)[:, None]
    with np.errstate(all="ignore"):
        values = formula({**function.parameters, "w0": places[0], "w1": places[1], "x": x})
    return np.broadcast_to(np.asarray(values, dtype=float), (x.size, places.shape[1]))
