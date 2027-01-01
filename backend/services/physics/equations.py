"""The loss of one network with its numbers, and how far the two sides of a law are apart."""

import re

import numpy as np

from core.told import equation, inside, largest, line
from services.physics.loss import Loss

LONGEST = 90  # a longer formula cannot be read in a panel
BINDS = {"+": 1, "-": 1, "*": 2, "/": 2, "^": 4}


def letter(name: str) -> str:
    """The slope `u·xx@1` is written u_xx1, as in a book on such equations."""
    return re.sub(r"[·@]+", "_", name.replace("·@", "·o").replace("@", "")).rstrip("_")


def written(program) -> str:
    """The steps of a term as one formula."""
    done = []
    for kind, *parts in program.steps:
        if kind == "number":
            plain = 1e-4 < abs(parts[0]) < 1e7 or not parts[0]
            whole = np.format_float_positional(parts[0], trim="-")
            text = whole if plain else f"{parts[0]:.15g}"
            done.append((text, 5 if parts[0] >= 0 else 0))
        elif kind == "name":
            done.append((letter(parts[0]), 5))
        elif kind == "call":
            name, *given = parts
            done.append((f"{name}({', '.join(done[a][0] for a in given)})", 5))
        elif kind == "if":
            return ""
        else:
            (a, left), (b, right), much = done[parts[0]], done[parts[1]], BINDS[kind]
            if kind == "*" and a in ("-1", "-1.0"):
                done.append((f"-{b}" if right > 1 else f"-({b})", 0))
                continue
            if kind == "+" and b == "0" or kind == "-" and b == "0":
                done.append((a, left))
                continue
            a = a if left >= much + (kind == "^") else f"({a})"
            b = b if right > much or (right == much and kind in "+*") else f"({b})"
            done.append((f"{a} {kind} {b}" if kind in "+-" else f"{a}{kind}{b}", much))
        if len(done[-1][0]) > LONGEST:
            return ""
    return done[-1][0]


def residual(loss: Loss, k: int, theta, one: int, at: int, name="r") -> dict:
    """The left side of term `k` minus the right one, at one of its points."""
    values, _ways = loss.values(k, theta)
    program = loss.reads[k].program
    value, text = _one(program(values), one, at), written(program)
    if not text:
        return line(name, value)
    given = {letter(n): _one(values[n], one, at) for n in program.names}
    return line(f"{name} = {text}", value, **given)


def _one(values, one, at) -> float:
    values = np.asarray(values, float)
    if not values.ndim:
        return float(values)
    values = values[min(one, len(values) - 1)] if values.ndim > 1 else values
    return float(values[min(at, len(values) - 1)])


def told(loss: Loss, theta, one: int = 0, most: int = 6) -> list[dict]:
    """Where the first term is broken most, and the loss as the sum of its terms."""
    names, rows, first = [], [], []
    for k, read in enumerate(loss.reads):
        name = re.sub(r"[\W_]", "", read.term.name.split(" ")[0])[:12] or f"{k + 1}"
        more = sum(one.rstrip("0123456789") == name for one in names)
        names.append(f"{name}{more + 1}" if more else name)
    parts, value = loss.parts(theta)[one], loss.value(theta)[one]
    for k, name in enumerate(names):
        weight, rows_k = loss.weights[one, k], loss.rows[k]
        if not weight:
            continue
        off = loss.off(k, theta)[0][one]
        share = np.broadcast_to(rows_k.share, (len(theta), len(off)))[one]
        there = np.flatnonzero(share)
        if not rows:
            worst = there[int(np.abs(off[there]).argmax())]
            known = loss.equations.variables
            places = [(n, _one(x, one, worst)) for n, x in rows_k.columns.items() if n in known]
            where = ", ".join(f"{n} = {x:.3g}" for n, x in places)
            first = [
                equation(f"Largest residual, at {where}", residual(loss, k, theta, one, worst))
            ]
        squares = [
            line(
                f"r_{i + 1}^2/n",
                off[i] ** 2 * share[i],
                **{f"r_{i + 1}": off[i], "n": 1 / share[i]},
            )
            for i in there
        ]
        rows.append(
            inside(
                line(
                    f"λ_{name}*L_{name}",
                    weight * parts[k],
                    **{f"λ_{name}": weight, f"L_{name}": parts[k]},
                ),
                equation("", largest(squares, most, parts[k]), total=(f"L_{name}", parts[k])),
            )
        )
    if small := loss.small[one]:
        rows.append(line("λ_w*W", small * parts[-1], λ_w=small, W=parts[-1]))
    return [*first, equation("Loss", rows, total=("L", value))]
