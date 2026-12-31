"""The equations of a transformer at one position: where a head looks, and the next symbol."""

import numpy as np

from core.losses import softmax
from core.told import equation, inside, largest, line, terms


def told(course, numbers, tokens, heads=None) -> list[dict]:
    """What the last position of `tokens` reads in the last layer, and what comes after it."""
    shape = course.net.shape
    reading = course.net.read(numbers.astype(np.float64), np.array([tokens]), heads)
    layer, here = shape.layers - 1, len(tokens) - 1
    # Every layer keeps one part for its attention, and one for its network if it has one.
    _even, _evened, query, key, _value, _told = reading.kept[layer * (1 + shape.network)]
    weights = reading.attention[layer][0, :, here]
    on = np.ones(shape.heads) if heads is None else np.asarray(heads)[layer]
    head = int(np.where(on > 0, weights.max(axis=1), -1).argmax())
    signs = [course.task.alphabet[k] for k in tokens]
    return [
        *_looks(shape, layer, head, query[0, head, here], key[0, head], weights[head], signs),
        *_next(reading.logits[0, here], course.task.alphabet, signs[-1]),
    ]


def _looks(shape, layer, head, query, key, weights, signs):
    size = shape.head_width
    fits = key @ query / np.sqrt(size)
    parts, rows = np.exp(fits), []
    for j, (fit, part) in enumerate(zip(fits, parts, strict=True)):
        row = line(f"exp(f_{j + 1})", part, **{f"f_{j + 1}": fit})
        product = terms(
            "", "q_{}*k_{}", zip(query, key[j], strict=True), ("s", float(key[j] @ query)), 8
        )
        scaled = line("f = s/sqrt(d)", fit, s=float(key[j] @ query), d=size)
        rows.append(inside(row, product, equation("", scaled)))
    best, whole = int(weights.argmax()), parts.sum()
    lead = f"Layer {layer + 1}, head {head + 1}, position {len(signs)} (“{signs[-1]}”): "
    lead += "exp of the scaled product of its query with the key of every position"
    share = line(
        f"w_{best + 1} = exp(f_{best + 1})/S",
        weights[best],
        S=whole,
        **{f"f_{best + 1}": fits[best]},
    )
    return [
        equation(lead, largest(rows, 8, whole), total=("S", whole)),
        equation(f"Largest attention weight: position {best + 1} (“{signs[best]}”)", share),
    ]


def _next(logits, alphabet, sign):
    best = int(logits.argmax())
    lead = f"Next symbol after “{sign}”: exp of the output z for every symbol"
    all_, chance = softmax(logits, best, lead, [str(k) for k in range(1, len(alphabet) + 1)], 8)
    named = ", ".join(f"{k + 1} = “{alphabet[k]}”" for k in np.argsort(-logits, kind="stable")[:3])
    chance["lead"] = f"Probability of the most likely symbol. Symbols: {named}"
    all_["total"]["text"], given = "N", chance["rows"][0]["given"]
    chance["rows"][0]["text"] = chance["rows"][0]["text"].replace("/S", "/N")
    given["N"] = given.pop("S")
    return [all_, chance]
