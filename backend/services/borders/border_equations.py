"""The equations of a step for the page of the borders, with the numbers of that step.

`one` is the place that is asked about, and `names` says which point of the page a training point
is.
"""

import numpy as np

from core.told import about, equation, largest, line, note
from services.borders import border_trees as trees

CLASS = ("orange", "blue")


def sigmoid(z):
    return float(1 / (1 + np.exp(-z)))


def turned(name, point, sign, old, new):
    """The perceptron was wrong about a point, and has moved its line."""
    lead = f"Point {name} is misclassified: its class y and its score s have different signs"
    names = {f"u_{j + 1}": old[j] for j in range(2)} | {"x_1": point[0], "x_2": point[1]}
    score = line("s = u_1*x_1 + u_2*x_2 + b_old", point @ old[:2] + old[2], **names, b_old=old[2])
    moves = [
        line(
            f"w_{j + 1} = u_{j + 1} + y*x_{j + 1}",
            new[j],
            **{f"u_{j + 1}": old[j], "y": sign, f"x_{j + 1}": point[j]},
        )
        for j in range(2)
    ]
    return [
        about(equation(lead, note("y", sign), score), point),
        equation("The new line", *moves, line("b = b_old + y", new[2], b_old=old[2], y=sign)),
    ]


def _kernel(learner, a, b, value, name="K", letters="ab"):
    p, q = letters
    names = {f"{p}_1": a[0], f"{p}_2": a[1], f"{q}_1": b[0], f"{q}_2": b[1]}
    product = f"{p}_1*{q}_1 + {p}_2*{q}_2"
    if learner.kernel == "line":
        return line(f"{name} = {product}", value, **names)
    if learner.kernel == "power":
        text = f"{name} = (γ*({product}) + 1)^d"
        return line(text, value, **names, γ=learner.narrow, d=learner.degree)
    text = f"{name} = exp(-γ*(({p}_1 - {q}_1)^2 + ({p}_2 - {q}_2)^2))"
    return line(text, value, **names, γ=learner.narrow)


def moved_pair(learner, x, signs, names, i, j, alike, away, before, after, gap):
    """One step of the support vector machine: two weights change together."""
    a, b = names[i], names[j]
    bend = max(alike[i, i] + alike[j, j] - 2 * alike[i, j], 1e-12)
    room = [
        learner.cost - before[k] if way > 0 else before[k]
        for k, way in ((i, signs[i]), (j, -signs[j]))
    ]
    step = min((away[i] - away[j]) / bend, *room)
    text = "t = min((v_a - v_b)/η, min(r_a, r_b))"
    given = {"v_a": away[i], "v_b": away[j], "η": bend, "r_a": room[0], "r_b": room[1]}
    return [
        equation(
            f"Points {a} and {b} violate the conditions most: their kernel value",
            about(_kernel(learner, x[i], x[j], alike[i, j]), x[i], x[j]),
            line("η = K_a + K_b - 2*K", bend, K_a=alike[i, i], K_b=alike[j, j], K=alike[i, j]),
        ),
        equation("Step size t, r is the room up to the limits 0 and C", line(text, step, **given)),
        equation(
            "Their new weights α",
            about(line("α_a = β_a + y_a*t", after[i], β_a=before[i], y_a=signs[i], t=step), x[i]),
            about(line("α_b = β_b - y_b*t", after[j], β_b=before[j], y_b=signs[j], t=step), x[j]),
        ),
        equation("Largest violation that is left", line("gap", gap)),
    ]


def decided(names, weights, signs, asked, bias):
    """The score of the asked point: a sum over the support vectors."""
    held = np.flatnonzero(weights)
    rows = [
        line(
            f"α_{names[k]}*y_{names[k]}*k_{names[k]}",
            weights[k] * signs[k] * asked[k],
            **{f"α_{names[k]}": weights[k], f"y_{names[k]}": signs[k], f"k_{names[k]}": asked[k]},
        )
        for k in held
    ]
    total = float((weights * signs) @ asked)
    shift = line("b", bias)
    return largest(rows, 5, total), shift, ("f", total + bias)


def two_shapes(place, name, parts, middles, spreads, naive):
    """Bayes for one point: how well each Gaussian fits, times how common its class is."""
    found, logs = [], []
    for c, (part, middle, spread) in enumerate(zip(parts, middles, spreads, strict=True)):
        (p, q), (_, r) = np.linalg.inv(spread)
        (u, v), size = place - middle, np.linalg.slogdet(spread)[1]
        far = p * u * u + 2 * q * u * v + r * v * v
        names = {
            "x_1": place[0],
            "x_2": place[1],
            f"m_{c}": middle[0],
            f"n_{c}": middle[1],
            f"p_{c}": p,
            f"r_{c}": r,
        }
        text = f"D_{c} = p_{c}*(x_1 - m_{c})^2 + r_{c}*(x_2 - n_{c})^2"
        if not naive:
            names[f"q_{c}"] = q
            text += f" + 2*q_{c}*(x_1 - m_{c})*(x_2 - n_{c})"
        logs.append(np.log(len(part)) - 0.5 * (size + far))
        lead = f"{name}, class {CLASS[c]}: squared distance D to its mean (m, n), "
        lead += "and log-likelihood L with its N points"
        found.append(
            equation(
                lead,
                about(line(text, far, **names), place, middle),
                line(
                    f"L_{c} = log(N_{c}) - (log(V_{c}) + D_{c})/2",
                    logs[-1],
                    **{f"N_{c}": len(part), f"V_{c}": np.exp(size), f"D_{c}": far},
                ),
            )
        )
    chance = line(
        "P = 1/(1 + exp(L_0 - L_1))", sigmoid(logs[1] - logs[0]), L_0=logs[0], L_1=logs[1]
    )
    return [*found, equation("Probability of the class blue", chance)]


def asked_nearest(place, name, x, y, names, squares, count):
    """The nearest stored points and their vote."""
    near = np.argsort(squares, kind="stable")[:count]
    rows = [
        about(
            line(
                f"d_{names[i]} = sqrt((x_1 - a_{names[i]})^2 + (x_2 - b_{names[i]})^2)",
                np.sqrt(squares[i]),
                **{
                    "x_1": place[0],
                    "x_2": place[1],
                    f"a_{names[i]}": x[i, 0],
                    f"b_{names[i]}": x[i, 1],
                },
            ),
            place,
            x[i],
        )
        for i in near[:5]
    ]
    many = "" if len(near) <= 5 else f", 5 of {len(near)}"
    blue = int(y[near].sum())
    return [
        equation(f"{name}: distances to its nearest stored points{many}", *rows),
        equation(
            "Share of the class blue among them",
            line("P = c/k", blue / len(near), c=blue, k=len(near)),
        ),
    ]


def purer(x, y, cut, reach):
    """What a cut gains: the Gini impurity before it, and on both sides."""
    held = trees.inside(x, cut.box, reach)
    low = held & (x[:, cut.axis] <= cut.at)
    parts = {"G": held, "G_1": low, "G_2": held & ~low}
    rows, given = [], {"N": len(x)}
    for name, part in parts.items():
        tail = name[1:]
        n, a = int(part.sum()), int(y[part].sum())
        value = 1 - (a / n) ** 2 - ((n - a) / n) ** 2
        text = f"{name} = 1 - (a{tail}/n{tail})^2 - ((n{tail} - a{tail})/n{tail})^2"
        rows.append(line(text, value, **{f"a{tail}": a, f"n{tail}": n}))
        given |= {name: value, f"n{tail}": n}
    where = f"x_{cut.axis + 1} = {cut.at:.3g}"
    gain = line("I = (n*G - n_1*G_1 - n_2*G_2)/N", 2 * cut.gain / len(x), **given)
    return [
        equation(
            f"Split at {where}: Gini impurity of the node and its parts, a of n points are blue",
            *rows,
        ),
        equation("Impurity removed, weighted by the share of all N points", gain),
    ]


def leaf_of(leaves, place, reach):
    return next(one for one in leaves if trees.inside(place[None], one.box, reach)[0])


def blue_in(name, y, rows):
    b = int(y[rows].sum())
    lead = f"{name} lies in a leaf with m points, b of them blue"
    return equation(lead, line("P = b/m", b / len(rows), b=b, m=len(rows)))


def joined_forest(name, y, rows, number, before):
    """The newest tree votes, and the forest is the mean of all votes."""
    b, m = int(y[rows].sum()), len(rows)
    vote = 2 * b / m - 1
    return [
        equation(
            f"{name}: vote of tree {number}, b of m points in its leaf are blue",
            line("v = 2*b/m - 1", vote, b=b, m=m),
        ),
        equation(
            "Mean vote of all trees, blue above 0",
            line(
                "F = ((T - 1)*F_old + v)/T",
                (before * (number - 1) + vote) / number,
                T=number,
                F_old=before,
                v=vote,
            ),
        ),
    ]


def judged(name, names, weight, wrong, error, word, new, said, before, words):
    """One stump of AdaBoost: its error, its vote, and the new weights."""
    rows = [line(f"w_{names[i]}", weight[i]) for i in np.flatnonzero(wrong)]
    found = [
        equation(
            "Weighted error: the weights of the misclassified points",
            largest(rows, 5, error),
            total=("ε", error),
        ),
        equation(
            "Weight of its vote", line("α = log((1 - ε)/max(ε, 0.0000000001))", word, ε=error)
        ),
    ]
    if wrong.any():
        i = int(np.where(wrong, weight, -1).argmax())
        whole = (weight * np.exp(word * wrong)).sum()
        lead = f"New weight of point {names[i]}, S is the sum of all new weights"
        found.append(equation(lead, line("u = w*exp(α)/S", new[i], w=weight[i], α=word, S=whole)))
    score = (before + word * said) / words
    text = "F = (T_old + α*h)/W"
    lead = f"{name}: h is the answer of this stump, W the sum of all vote weights. Blue above 0"
    return [*found, equation(lead, line(text, score, T_old=before, α=word, h=said, W=words))]


def first_guess(chance, start):
    return [
        equation(
            "Initial score: the logarithm of the odds", line("F = log(c/(1 - c))", start, c=chance)
        )
    ]


def corrected(name, names, y, rest, now, rows, rate, before, own, loss):
    """One tree of gradient boosting: what is still wrong, and what its leaf adds."""
    i = int(rows[np.abs(rest[rows]).argmax()])
    above, below = rest[rows].sum(), (now[rows] * (1 - now[rows])).sum()
    step = rate * above / below if below > 1e-150 else 0.0
    parts = (np.logaddexp(0, own) - y * own) / len(y)
    terms = [
        line(
            f"(log(1 + exp(F_{names[k]})) - y_{names[k]}*F_{names[k]})/n",
            part,
            **{f"F_{names[k]}": own[k], f"y_{names[k]}": y[k], "n": len(y)},
        )
        for k, part in enumerate(parts)
    ]
    here = name[0].lower() + name[1:]
    return [
        equation(
            f"Residual of point {names[i]}, the largest in the leaf of {here}",
            line("r = y - p", rest[i], y=y[i], p=now[i]),
        ),
        equation(
            "What this leaf adds: R sums its residuals, H the values p*(1 - p)",
            line("v = η*R/H", step, η=rate, R=above, H=below) if below > 1e-150 else line("v", 0.0),
        ),
        equation(
            f"{name}: new score and probability of blue",
            line("F = F_old + v", before + step, F_old=before, v=step),
            line("P = 1/(1 + exp(-F))", sigmoid(before + step), F=before + step),
        ),
        equation(
            "Loss of the training points (cross-entropy)",
            largest(terms, 5, loss),
            total=("L", loss),
        ),
    ]
