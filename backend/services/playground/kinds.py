"""What kind of model somebody has typed in, found from its mathematics and not from its name.

A model is linear in its weights if its second derivative by them is 0 everywhere. That is read off
the steps of the formula, so it is proven and not measured. What cannot be proven gets no name.

If the whole cost is a square in the weights, its minimum is the solution of linear equations, and
every algorithm can be held against it.
"""

from math import inf

import numpy as np

from core.errors import InvalidInput
from services.playground.own_data import Rows
from services.playground.own_model import Formulas, OwnModel

# More than these weights are counted instead of named.
MOST_NAMED = 4
LOSS = "a_prediction"


def degrees(steps, names) -> list[float]:
    """Of which degree every step is as a polynomial in some names. Infinite is none, or unknown."""
    found: list[float] = []
    for kind, *parts in steps:
        if kind in ("number", "name"):
            found.append(1 if kind == "name" and parts[0] in names else 0)
            continue
        of = [found[k] for k in (parts[1:] if kind in ("call", "if") else parts)]
        if not any(of):
            found.append(0)
        elif kind in ("+", "-"):
            found.append(max(of))
        elif kind == "*":
            found.append(sum(of))
        elif kind == "/":
            found.append(of[0] if not of[1] else inf)
        elif kind == "if":
            found.append(max(of[2:]) if not any(of[:2]) else inf)
        elif kind == "^":
            what, *power = steps[parts[1]]
            whole = what == "number" and power[0] >= 0 and power[0] == int(power[0])
            found.append(of[0] * int(power[0]) if whole else inf)
        else:
            found.append(inf)
    return found


def loss_kind(formulas: Formulas, loss: str) -> str:
    """ "squared", "logistic" or nothing: what the loss makes of a prediction, tried at numbers."""
    try:
        alone = Formulas(LOSS, loss, formulas.columns)
    except InvalidInput:
        return ""
    if "diff" in loss or "p(" in loss.replace(" ", ""):
        return ""
    p, y = np.meshgrid(np.linspace(-3, 3, 13), (0.0, 1.0))
    values = dict.fromkeys(alone.weights, 0.0) | dict.fromkeys(formulas.columns, 1.0)
    with np.errstate(all="ignore"):
        cost = np.broadcast_to(
            np.asarray(alone.cost(values | {LOSS: p.ravel(), "y": y.ravel()}), float), p.size
        )
    for name, usual in (
        ("squared", (p - y) ** 2),
        ("logistic", np.logaddexp(0, p) - y * p),
    ):
        usual = usual.ravel()
        if not np.isfinite(cost).all() or np.ptp(cost) < 1e-9:
            return ""
        # The same but for a factor and a number that is added.
        much = np.ptp(cost) / np.ptp(usual)
        if np.ptp(cost - much * usual) < 1e-9 * max(1, np.ptp(cost)):
            return name
    return ""


def kind_of(model: OwnModel, loss: str) -> dict | None:
    """What the model is called, and why. None if it is no model of data, or if that is unsure."""
    formulas, names = model.formulas, model.learned
    if not formulas.learns:
        return None
    steps = formulas.model.steps
    weights = degrees(steps, set(names))[-1]
    if not weights:
        return None
    if weights > 1:
        return _bent(model, steps)
    grade = degrees(steps, set(formulas.columns))[-1]
    how = loss_kind(formulas, loss) if loss.strip() else ""
    told = {"linear": True, "grade": None if grade == inf else int(grade)}
    form = (
        "constant" if not grade
        else "linear" if grade == 1
        else f"polynomial of degree {int(grade)}" if grade < inf
        else "fixed functions of the columns"
    )  # fmt: skip
    if how == "logistic":
        name = "Logistic regression" + ("" if grade <= 1 else f", {form}")
    elif how == "squared":
        name = (
            "Linear regression" if grade <= 1
            else f"Polynomial regression, degree {int(grade)}" if grade < inf
            else "Linear regression on fixed functions of the columns"
        )  # fmt: skip
    else:
        name = "Linear model" if grade == 1 else f"Linear in its weights, {form}"
    return told | {"name": name, "why": f"Linear in its weights, {form}"}


def _bent(model: OwnModel, steps) -> dict | None:
    """Which weights bend the prediction. Only what a second difference confirms is said."""
    names, rng = model.learned, np.random.default_rng(0)
    bent = [name for name in names if degrees(steps, {name})[-1] > 1]
    columns = {name: rng.uniform(-2, 2, 24) for name in model.formulas.columns}
    sure = []
    for name in bent or [None]:
        by = np.array([name in (None, one) for one in names], float) * 0.37
        for _ in range(4):
            at, rows = rng.normal(size=len(names)), Rows(columns, np.zeros(24))
            with np.errstate(all="ignore"):
                one, mid, two = (model.predict(rows, at + k * by) for k in (-1, 0, 1))
            off = np.abs(one - 2 * mid + two)
            if np.isfinite(off).any() and np.nanmax(off) > 1e-7 * max(1, np.nanmax(np.abs(mid))):
                sure.append(name)
                break
    if not sure or len(sure) < len(bent):
        return None
    some = ", ".join(sure) if bent and len(sure) <= MOST_NAMED else ""
    name = (
        "Nonlinear: products of weights" if not bent
        else f"Nonlinear in {some}" if some
        else f"Nonlinear in {len(sure)} of {len(names)} weights"
    )  # fmt: skip
    return {"linear": False, "grade": None, "name": name, "why": "Nonlinear in its weights"}


def same_as_linear(model: OwnModel, kind: dict | None, columns) -> bool:
    """Whether ordinary linear regression over all columns is the same model with the same cost.

    Both then say the same with the right weights, whatever they are called.
    """
    only = not (model.formulas.l1 or model.formulas.l2 or model.formulas.equations)
    if not kind or kind["name"] != "Linear regression" or not only:
        return False
    rng, count = np.random.default_rng(1), 4 * (len(model.learned) + len(columns))
    columns = {name: rng.normal(size=count) for name in columns}
    rows, size = Rows(columns, np.zeros(count)), len(model.learned)
    none = model.predict(rows, np.zeros(size))
    own = np.column_stack([model.predict(rows, one) - none for one in np.eye(size)])
    line = np.column_stack([np.ones(count), *columns.values()])
    ranks = [np.linalg.matrix_rank(m) for m in (own, line, np.column_stack([own, line, none]))]
    return bool(ranks[0] == ranks[1] == ranks[2])


def exact(model: OwnModel, seen: Rows) -> dict | None:
    """The lowest cost, if the cost is a square in the weights: from equations, without steps."""
    grade = degrees(model.formulas.cost.steps, set(model.learned))[-1]
    if not 1 <= grade <= 2:
        return None
    w = np.zeros(len(model.learned))
    with np.errstate(all="ignore"):
        bend = model.calculate_hessian(seen, w)
        for _ in range(2):  # the second time only takes away what rounding has left
            slope = model.calculate_gradient_at_point(seen, w)
            if not (np.isfinite(bend).all() and np.isfinite(slope).all()):
                return None
            # Weights of very different sizes are no reason to call one of them undecided.
            size = np.sqrt(np.where(np.diag(bend) > 0, np.diag(bend), 1))
            even = bend / np.outer(size, size)
            if np.linalg.eigvalsh(even)[0] < -1e-9:
                return None
            by, _off, rank, _values = np.linalg.lstsq(even, -slope / size, rcond=1e-11)
            w = w + by / size
        cost = model.calculate_cost(seen, w)
        left = np.linalg.norm(model.calculate_gradient_at_point(seen, w) / size)
    if not np.isfinite(cost) or left > 1e-6 * max(1, np.linalg.norm(slope / size), abs(cost)):
        return None
    return {
        "weights": dict(zip(model.learned, w.tolist(), strict=True)),
        "cost": float(cost),
        "unique": bool(rank == len(w)),
    }
