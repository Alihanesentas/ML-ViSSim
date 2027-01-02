"""Curves through noisy points, and how sure they are."""

from functools import partial

import numpy as np

from core.errors import InvalidInput
from core.told import about, equation, inside, line, mean_of, note, terms
from labs.lab import (
    Asked,
    Choice,
    Dial,
    Example,
    Frame,
    Lab,
    Method,
    band,
    curve,
    dots,
    lines,
    number,
    of_desk,
    shown,
)
from services.borders.border_trees import answers, grow, last

WIDE = 1.6
LINE = np.linspace(-WIDE, WIDE, 161)
BOX = (-WIDE, -2.2, WIDE, 2.2)
TRUTHS = {
    "wave": lambda x: np.sin(3 * x),
    "line": lambda x: 0.8 * x,
    "bump": lambda x: 1.8 * np.exp(-((3 * x) ** 2)) - 0.6,
    "step": lambda x: np.where(x < 0, -0.8, 0.8),
}


MOST_GIVEN = 80  # rows of a table, as many as the page can make by itself


def _rows(s):
    """Of a table: the places and values to learn from, and those that are kept back."""
    x, y = of_desk(s).curve()
    held = of_desk(s).held(s.seed if hasattr(s, "seed") else 0)
    order = np.random.default_rng(1).permutation(np.flatnonzero(~held))[:MOST_GIVEN]
    return x[order], y[order], x[held], y[held]


def _points(s):
    """The points in the order in which they become known."""
    if of_desk(s):
        return _rows(s)[:2]
    rng = np.random.default_rng(s.data_seed)
    x = rng.uniform(-1.5, 1.5, s.rows)
    # The gap lies right of the middle: its points go to the left of it.
    x = np.where((x > 0.1) & (x < 0.1 + s.gap), 0.1 - (x - 0.1) / max(s.gap, 1e-9) * 1.4, x)
    y = TRUTHS[s.truth](x) + s.noise * rng.normal(size=s.rows)
    if s.added:
        more = np.array(s.added)
        x, y = np.append(x, more[:, 0]), np.append(y, more[:, 1])
    if not len(x):
        raise InvalidInput("At least one point is needed")
    return x, y


def _away(s, fit) -> float:
    """How far the curve is from the true one, on average over the width of the points.

    Nobody knows the true one of a table, so there it is how far the rows kept back are from it.
    """
    if of_desk(s):
        *_, x, y = _rows(s)
        return of_desk(s).unit * float(np.sqrt(np.mean((np.interp(x, LINE, fit) - y) ** 2)))
    inner = np.abs(LINE) <= 1.5
    return float(np.sqrt(np.mean((fit - TRUTHS[s.truth](LINE))[inner] ** 2)))


def _truth(s):
    if of_desk(s):
        *_, x, y = _rows(s)
        return dots(np.column_stack([x, y]), "soft", size=0.8, alpha=0.7)
    return curve(LINE, TRUTHS[s.truth](LINE), "soft", dash=True, width=1.5)


def _unit(s) -> float:
    return of_desk(s).unit if of_desk(s) else 1.0


def _off(s) -> str:
    return "RMS error on held-out rows" if of_desk(s) else "RMS error to the true function"


def _asked(x, value, math, points=None, strong=()):
    """The place x of a curve: the point of the curve, and the points that count most for it."""
    layers = [lines([[[x, BOX[1]], [x, BOX[3]]]], "soft", dash=True, width=1, alpha=0.8)]
    if len(strong):
        layers.append(dots(points[list(strong)], "ink", ring=True))
    layers.append(dots([[x, value]], "ink", size=1.3))
    return Asked(f"x = {number(x)}", (x, value), math, layers)


def _strongest(parts, most=3) -> list[int]:
    return [int(k) for k in np.argsort(-np.abs(parts), kind="stable")[:most]]


def _row(x, y, i) -> dict:
    """The numbers of one point, as they stand in the data."""
    return equation(f"Point {i}", line(f"x_{i}", x[i - 1]), line(f"y_{i}", y[i - 1]))


def _sure(s, prior, solve):
    """Curves that know how sure they are: one more point in every frame."""
    x, y = _points(s)
    truth, z = _truth(s), np.random.default_rng(s.seed).normal(size=(len(LINE), 5))
    count = len(x)
    for k in sorted(shown(count, 60)):
        mean, spread, tell, ask = (
            solve(x[:k], y[:k]) if k else (np.zeros(len(LINE)), prior, None, None)
        )
        wide = np.sqrt(np.maximum(np.diag(spread), 0))
        # Five curves drawn from the belief itself.
        size, way = np.linalg.eigh(spread)
        some = mean[:, None] + way * np.sqrt(np.maximum(size, 0)) @ z
        if of_desk(s):
            *_, near, there = _rows(s)
            inside = np.abs(there - np.interp(near, LINE, mean)) <= 2 * np.hypot(
                np.interp(near, LINE, wide), s.believed
            )
        else:
            inside = np.abs(TRUTHS[s.truth](LINE) - mean) <= 2 * wide + 1e-9
        layers = [band(LINE, mean - 2 * wide, mean + 2 * wide, 0), truth]
        layers += [curve(LINE, one, 0, alpha=0.35, width=1) for one in some.T]
        layers += [curve(LINE, mean, 0, width=2.5), dots(np.column_stack([x[:k], y[:k]]), 1)]
        if k:
            layers.append(dots([[x[k - 1], y[k - 1]]], 1, ring=True))
            # The equations are those of the place on the line next to the newest point.
            at = int(np.abs(LINE - x[k - 1]).argmin())
        away = _away(s, mean)
        say = "The prior: before any data, all curves of this kind are possible."
        if k:
            say = f"Posterior after {k} points, with a 95 % credible band."
        yield Frame(
            k,
            say.replace("1 points are", "1 point is"),
            layers,
            [
                (number(away), _off(s)),
                (number(_unit(s) * 4 * wide.mean()), "mean width of the band"),
            ],
            {_off(s): away, "width of the band": _unit(s) * 4 * wide.mean()},
            {
                "Points used": f"{k} of {count}",
                "Held-out rows inside band and noise"
                if of_desk(s)
                else "True function inside the band": f"{100 * inside.mean():.0f} %",
            },
            BOX,
            [*tell(at, mean[at]), _wide(at, spread, wide, mean)] if k else [],
            ask,
        )


def _band(mean, variance) -> list[dict]:
    """The credible band at a place, from its mean and its variance."""
    wide = np.sqrt(max(variance, 0))
    return [
        equation("Standard deviation", line("σ = sqrt(V)", wide, V=max(variance, 0))),
        equation(
            "95 % credible band",
            line("u = m + 2*σ", mean + 2 * wide, m=mean, σ=wide),
            line("l = m - 2*σ", mean - 2 * wide, m=mean, σ=wide),
        ),
    ]


def _wide(at, spread, wide, mean):
    told = equation(
        f"Standard deviation at x = {number(LINE[at])}",
        line("σ = sqrt(V)", wide[at], V=spread[at, at]),
    )
    return about(told, (LINE[at], mean[at]))


def bayes(s):
    """Bayesian regression with powers of x: a Gaussian belief about every weight."""

    def powers(x):
        return x[:, None] ** np.arange(s.degree + 1)

    over, noise = powers(LINE), max(s.believed, 1e-3) ** 2

    def solve(x, y):
        a = powers(x)
        spread = np.linalg.inv(np.eye(s.degree + 1) / s.prior**2 + a.T @ a / noise)
        middle = spread @ a.T @ y / noise

        def tell(at, mean):
            place = number(LINE[at])
            return [
                about(terms(
                    f"Posterior mean at x = {place}",
                    "m_{}*x_{}",
                    ((j, m, v) for j, (m, v) in enumerate(zip(middle, over[at], strict=True))),
                    ("m(x)", mean),
                ), (LINE[at], mean)),
                equation(
                    "Posterior precision of weight 1",
                    line("A_11 = 1/τ^2 + S/σ_n^2", 1 / s.prior**2 + (a.T @ a)[1, 1] / noise,
                         τ=s.prior, S=(a.T @ a)[1, 1], σ_n=np.sqrt(noise)),
                ),
            ]  # fmt: skip

        ask = partial(_powers_at, x, y, a, spread, middle, noise)
        return over @ middle, over @ spread @ over.T, tell, ask

    yield from _sure(s, s.prior**2 * over @ over.T, solve)


def _powers_at(points, y, a, spread, middle, noise, x, _):
    """Bayesian regression at x: every power with its weight, and every weight from the points."""
    x = float(np.clip(x, -WIDE, WIDE))
    power, pull = x ** np.arange(len(middle)), a.T @ y / noise
    mean, wide = float(power @ middle), spread @ power

    def rows_of(j):
        sums = terms(
            f"b_{j}, sum over the points",
            "a_{}*t_{}",
            ((i, a[i - 1, j], y[i - 1] / noise) for i in range(1, len(y) + 1)),
            (f"b_{j}", pull[j]),
            most=400,
            below=lambda i: [
                equation(
                    f"Point {i}",
                    line(f"a_{i} = X_{i}^{j}", a[i - 1, j], **{f"X_{i}": points[i - 1]}),
                    line(f"t_{i} = Y_{i}/σ_n^2", y[i - 1] / noise,
                         **{f"Y_{i}": y[i - 1], "σ_n": np.sqrt(noise)}),
                )
            ],
        )  # fmt: skip
        return sums

    def weight(j):
        return [
            equation("", line(f"x_{j} = x^{j}", power[j], x=x)),
            terms(
                f"Posterior weight {j}: row {j} of the posterior covariance times b",
                f"C_{j}_{{}}*b_{{}}",
                ((k, spread[j, k], pull[k]) for k in range(len(middle))),
                (f"m_{j}", middle[j]),
                below=lambda k: [rows_of(k)] if k == j else [],
            ),
        ]

    pairs = ((j, m, v) for j, (m, v) in enumerate(zip(middle, power, strict=True)))
    math = [
        terms(
            f"Posterior mean at x = {number(x)}", "m_{}*x_{}", pairs, ("m(x)", mean), below=weight
        ),
        terms(
            "Posterior variance",
            "x_{}*v_{}",
            ((j, p, v) for j, (p, v) in enumerate(zip(power, wide, strict=True))),
            ("V", float(power @ wide)),
            below=lambda j: [
                terms(
                    "",
                    f"C_{j}_{{}}*x_{{}}",
                    ((k, spread[j, k], power[k]) for k in range(len(middle))),
                    (f"v_{j}", wide[j]),
                )
            ],
        ),
        *_band(mean, float(power @ wide)),
    ]
    return _asked(x, mean, math)


def _smooth(far, s):
    return np.exp(-(far**2) / (2 * s.length**2))


KERNELS = {
    "smooth": _smooth,
    "rough": lambda far, s: np.exp(-far / s.length),
    "again": lambda far, s: np.exp(-2 * np.sin(np.pi * far / s.period) ** 2 / s.length**2),
}


def gaussian_process(s):
    """A belief about the curve itself: places that lie close together have similar values."""

    def kernel(a, b):
        return s.height**2 * KERNELS[s.kernel](np.abs(a[:, None] - b[None]), s)

    prior = kernel(LINE, LINE)

    def solve(x, y):
        known = kernel(x, x) + (s.believed**2 + 1e-8) * np.eye(len(x))
        cross = kernel(LINE, x)
        weights, less = np.linalg.solve(known, y), cross @ np.linalg.solve(known, cross.T)
        spread = prior - less

        def tell(at, mean):
            return [
                terms(
                    f"Posterior mean at x = {number(LINE[at])}",
                    "k_{}*α_{}",
                    (
                        (i + 1, k, a)
                        for i, (k, a) in enumerate(zip(cross[at], weights, strict=True))
                    ),
                    ("m(x)", mean),
                    most=11,
                    at=np.column_stack([x, y]),
                ),
                about(
                    equation(
                        "Posterior variance",
                        line("V = k_0 - r", spread[at, at], k_0=prior[at, at], r=less[at, at]),
                    ),
                    (LINE[at], mean),
                ),
            ]

        ask = partial(_kernel_at, s, kernel, x, y, known, weights)
        return cross @ weights, spread, tell, ask

    yield from _sure(s, prior, solve)


KERNEL_TEXTS = {
    "smooth": ("A^2*exp(-{d}^2/(2*l^2))", ("A", "l")),
    "rough": ("A^2*exp(-{d}/l)", ("A", "l")),
    "again": ("A^2*exp(-2*sin(pi*{d}/P)^2/l^2)", ("A", "l", "P")),
}


def _kernel_at(s, kernel, points, y, known, weights, x, _):
    """A Gaussian process at x: how near every point is, and what weight it has."""
    x = float(np.clip(x, -WIDE, WIDE))
    near = kernel(np.array([x]), points)[0]
    away, mean = np.linalg.solve(known, near), float(near @ weights)
    at_points = known @ weights - (s.believed**2 + 1e-8) * weights
    text, names = KERNEL_TEXTS[s.kernel]
    numbers = {name: {"A": s.height, "l": s.length, "P": s.period}[name] for name in names}

    def nearness(i):
        d = f"d_{i}"
        return [
            equation(
                f"Kernel between x and point {i}",
                line(f"{d} = abs(x - X_{i})", abs(x - points[i - 1]), x=x, **{f"X_{i}": points[i - 1]}),
                line(f"k_{i} = " + text.format(d=d), near[i - 1],
                     **{d: abs(x - points[i - 1])}, **numbers),
            )
        ]  # fmt: skip

    def both(i):
        return [
            *nearness(i),
            equation(
                f"Weight of point {i}: how far its value is from the curve there",
                line(f"α_{i} = (Y_{i} - m_{i})/(σ_n^2 + 1e-8)", weights[i - 1],
                     **{f"Y_{i}": y[i - 1], f"m_{i}": at_points[i - 1], "σ_n": s.believed}),
            ),
        ]  # fmt: skip

    count = range(1, len(points) + 1)
    less = float(near @ away)
    math = [
        terms(
            f"Posterior mean at x = {number(x)}, sum over the points",
            "k_{}*α_{}",
            ((i, near[i - 1], weights[i - 1]) for i in count),
            ("m(x)", mean),
            most=400,
            below=both,
        ),
        terms(
            "What the points take away from the variance",
            "k_{}*β_{}",
            ((i, near[i - 1], away[i - 1]) for i in count),
            ("r", less),
            most=400,
            below=nearness,
        ),
        equation("Posterior variance", line("V = A^2 - r", s.height**2 - less, A=s.height, r=less)),
        *_band(mean, s.height**2 - less),
    ]
    strong = _strongest(near * weights)
    return _asked(x, mean, math, np.column_stack([points, y]), strong)


def _path(s, solve, least, why):
    """The same curve with a weaker and weaker penalty. `why` tells where a weight comes from."""
    x, y = _points(s)
    powers = np.arange(1, s.degree + 1)
    table, over = x[:, None] ** powers, LINE[:, None] ** powers
    middle, wide = table.mean(axis=0), table.std(axis=0)
    if np.any(wide < 1e-9):
        raise InvalidInput("The points need at least two different x values")
    table, over = (table - middle) / wide, (over - middle) / wide
    truth, cloud = _truth(s), dots(np.column_stack([x, y]), 1)
    weights = np.zeros(s.degree)
    for k, price in enumerate(np.geomspace(s.most, least, 61)):
        weights, math = solve(table, y - y.mean(), price, weights)
        fit = y.mean() + over @ weights
        away, error = _away(s, fit), _unit(s) * float(np.std(y - y.mean() - table @ weights))
        yield Frame(
            k,
            f"λ = {number(price)}: {np.count_nonzero(weights)} of {s.degree} weights are not zero.",
            [truth, cloud, curve(LINE, fit, 0, width=2.5)],
            [
                (number(away), _off(s)),
                (number(error), "RMS error to the points"),
            ],
            {
                "weights": {
                    f"x^{p}" if p > 1 else "x": w for p, w in zip(powers, weights, strict=True)
                }
            },
            {"Penalty λ": number(price), "Norm of the weights": number(np.abs(weights).sum())},
            BOX,
            math,
            partial(
                _weighted_at, x, y, table, middle, wide, weights, why(table, y, price, weights)
            ),
        )


def _weighted_at(x_, y, table, middle, wide, weights, why, x, _):
    """A penalized polynomial at x: every power, scaled as in the fit, with its weight."""
    x = float(np.clip(x, -WIDE, WIDE))
    powers = np.arange(1, len(weights) + 1)
    scaled = (x**powers - middle) / wide
    value = float(y.mean() + scaled @ weights)

    def below(j):
        names = {"x": x, f"μ_{j}": middle[j - 1], f"s_{j}": wide[j - 1]}
        return [
            equation(
                f"The power {j} of x, scaled to mean 0 and standard deviation 1",
                line(f"z_{j} = (x^{j} - μ_{j})/s_{j}", scaled[j - 1], **names),
            ),
            *why(j - 1),
        ]

    mean = inside(
        line("mean(y)", y.mean()),
        mean_of("", "Y", enumerate(y, 1), y.mean(), below=lambda i: [_row(x_, y, i)]),
    )
    math = [
        terms(
            f"Curve at x = {number(x)}",
            "w_{}*z_{}",
            zip(powers, weights, scaled, strict=True),
            ("f(x)", value),
            plus=mean,
            below=below,
        )
    ]
    return _asked(x, value, math)


def ridge(s):
    """Least squares with a price on the squares of the weights."""

    def solve(table, y, price, _):
        weights = np.linalg.solve(table.T @ table + price * np.eye(table.shape[1]), table.T @ y)
        rest, j = y - table @ weights, int(np.abs(weights).argmax())
        own = table[:, j] @ (rest + table[:, j] * weights[j])
        return weights, [
            equation(
                f"Largest weight, x^{j + 1}, with the others fixed",
                line(f"w_{j + 1} = ρ/(n + λ)", weights[j], ρ=own, n=len(y), λ=price),
            ),
            equation(
                "Cost",
                line("SSE", rest @ rest),
                line("λ*W", price * (weights @ weights), λ=price, W=weights @ weights),
                total=("J", rest @ rest + price * (weights @ weights)),
            ),
        ]

    def why(table, y, price, weights):
        """A weight of ridge with the others fixed: a sum over the points."""
        mean, n = y.mean(), len(y)
        rest = y - mean - table @ weights

        def of(j):
            left = rest + table[:, j] * weights[j]
            own, k = table[:, j] @ left, j + 1
            return [
                equation(
                    f"Weight {k} with the others fixed",
                    line(f"w_{k} = ρ_{k}/(n + λ)", weights[j], **{f"ρ_{k}": own}, n=n, λ=price),
                ),
                terms(
                    f"ρ_{k}: column {k} times what the other weights leave over",
                    "c_{}*e_{}",
                    ((i + 1, table[i, j], left[i]) for i in range(n)),
                    (f"ρ_{k}", own),
                    most=400,
                ),
            ]

        return of

    yield from _path(s, solve, 1e-4, why)


def lasso(s):
    """Least squares with a price on the size of the weights: one weight after the other."""

    wished = {}

    def solve(table, y, price, weights):
        weights, rest, wishes = weights.copy(), y - table @ weights, np.zeros(len(weights))
        wished["now"] = wishes
        for _ in range(3000):
            most = 0.0
            for j in range(len(weights)):
                # Every column has the length √rows, so one weight alone is solved at once.
                wishes[j] = wish = weights[j] + table[:, j] @ rest / len(y)
                new = np.sign(wish) * max(abs(wish) - price / len(y), 0.0)
                if new != weights[j]:
                    rest -= (new - weights[j]) * table[:, j]
                    most, weights[j] = max(most, abs(new - weights[j])), new
            if most < 1e-6:
                break
        large = np.sort(np.argsort(-np.abs(wishes))[:3])
        return weights, [
            equation(
                "Coordinate descent, soft threshold",
                *(
                    line(f"w_{j + 1} = sign(ρ_{j + 1})*max(abs(ρ_{j + 1}) - λ/n, 0)", weights[j],
                         **{f"ρ_{j + 1}": wishes[j]}, λ=price, n=len(y))
                    for j in large
                ),
            ),
            equation(
                "Cost",
                line("SSE/2", rest @ rest / 2, SSE=rest @ rest),
                line("λ*W", price * np.abs(weights).sum(), λ=price, W=np.abs(weights).sum()),
                total=("J", rest @ rest / 2 + price * np.abs(weights).sum()),
            ),
        ]  # fmt: skip

    def why(table, y, price, _weights):
        """A weight of the lasso as its last update has set it."""
        wishes, n = wished["now"], len(y)

        def of(j):
            k, wish = j + 1, wishes[j]
            new = np.sign(wish) * max(abs(wish) - price / n, 0.0)
            text = f"w_{k} = sign(ρ_{k})*max(abs(ρ_{k}) - λ/n, 0)"
            return [
                equation(
                    f"Weight {k}, last update of coordinate descent",
                    line(text, new, **{f"ρ_{k}": wish}, λ=price, n=n),
                )
            ]

        return of

    yield from _path(s, solve, 1e-2, why)


def tube(s):
    """Support vector regression: only points outside of a tube pull at the curve (SMO)."""
    x, y = _points(s)
    n = len(x)

    def kernel(a, b):
        return np.exp(-s.narrow * (a[:, None] - b[None]) ** 2)

    known, cross = kernel(x, x), kernel(LINE, x)
    # Two weights for each point: one pulls up, one pulls down.
    side, rows = np.repeat([1.0, -1.0], n), np.tile(np.arange(n), 2)
    pull, slope = np.zeros(2 * n), s.tube - side * np.tile(y, 2)
    seen, truth, most = shown(4000, 70), _truth(s), 4000
    for step in range(most + 1):
        wish = -side * slope
        up = np.where(side > 0, pull < s.cost, pull > 0)
        down = np.where(side > 0, pull > 0, pull < s.cost)
        i, j = np.argmax(np.where(up, wish, -np.inf)), np.argmin(np.where(down, wish, np.inf))
        gap = wish[i] - wish[j]
        done = gap < 1e-3 or step == most
        a, b = rows[i], rows[j]
        move = wanted = gap / max(known[a, a] + known[b, b] - 2 * known[a, b], 1e-12)
        move = min(move, s.cost - pull[i] if side[i] > 0 else pull[i])
        move = min(move, pull[j] if side[j] > 0 else s.cost - pull[j])
        if step in seen or done:
            weights = pull[:n] - pull[n:]
            free = (pull > 1e-9 * s.cost) & (pull < s.cost * (1 - 1e-9))
            shift = wish[free].mean() if free.any() else (wish[i] + wish[j]) / 2
            fit, held = cross @ weights + shift, np.abs(weights) > 1e-9 * s.cost
            away = _away(s, fit)
            yield Frame(
                step,
                "Converged: only the marked support vectors define the curve."
                if done
                else f"{held.sum()} support vectors. All other points lie inside the ε-tube.",
                [
                    band(LINE, fit - s.tube, fit + s.tube, 0),
                    truth,
                    curve(LINE, fit, 0, width=2.5),
                    dots(np.column_stack([x, y]), 1),
                    dots(np.column_stack([x, y])[held], 1, ring=True),
                ],
                [
                    (number(away), _off(s)),
                    (str(held.sum()), "support vectors"),
                ],
                {_off(s): away},
                {"Largest KKT violation": number(max(gap, 0)), "Points": str(n)},
                BOX,
                [
                    about(equation(
                        f"Next pair (SMO), points {a + 1} and {b + 1}",
                        line("g = m_i - m_j", gap, m_i=wish[i], m_j=wish[j]),
                        line("t = g/(K_ii + K_jj - 2*K_ij)", wanted, g=gap, K_ii=known[a, a],
                             K_jj=known[b, b], K_ij=known[a, b]),
                        note("t, clipped to 0 ≤ α ≤ C", move),
                    ), (x[a], y[a]), (x[b], y[b])),
                    terms(
                        f"Curve at x = {number(LINE[80])}",
                        "β_{}*k_{}",
                        ((p + 1, weights[p], cross[80, p]) for p in np.flatnonzero(held)),
                        ("f(x) - b", cross[80] @ weights),
                        most=10,
                    ),
                ]
                if held.any()
                else [
                    equation(
                        f"Next pair (SMO), points {a + 1} and {b + 1}",
                        line("g = m_i - m_j", gap, m_i=wish[i], m_j=wish[j]),
                    )
                ],
                partial(_tube_at, s, x, y, weights, pull.copy(), float(shift)),
            )  # fmt: skip
        if done:
            return
        pull[i] += side[i] * move
        pull[j] -= side[j] * move
        slope += side * move * (known[a] - known[b])[rows]


def _tube_at(s, points, y, weights, pull, shift, x, _):
    """The curve of support vector regression at x: every support vector, and how near it is."""
    x, n = float(np.clip(x, -WIDE, WIDE)), len(points)
    near = np.exp(-s.narrow * (x - points) ** 2)
    held = np.flatnonzero(np.abs(weights) > 0)
    value = float(near @ weights + shift)

    def below(i):
        p = i - 1
        return [
            equation(
                f"Point {i}",
                line(f"k_{i} = exp(-γ*(x - X_{i})^2)", near[p], γ=s.narrow, x=x, **{f"X_{i}": points[p]}),
                line(f"β_{i} = a_{i} - b_{i}", weights[p], **{f"a_{i}": pull[p], f"b_{i}": pull[n + p]}),
                line(f"Y_{i}", y[p]),
            )
        ]  # fmt: skip

    math = [
        terms(
            f"Curve at x = {number(x)}, sum over the support vectors",
            "β_{}*k_{}",
            ((p + 1, weights[p], near[p]) for p in held),
            ("f(x)", value),
            most=400,
            plus=line("b", shift),
            below=below,
        ),
        equation(
            "Edges of the tube",
            line("u = f + ε", value + s.tube, f=value, ε=s.tube),
            line("l = f - ε", value - s.tube, f=value, ε=s.tube),
        ),
    ]
    strong = [p for p in _strongest(near * weights) if weights[p]]
    return _asked(x, value, math, np.column_stack([points, y]), strong)


def boosting(s):
    """Small trees in a row, each for what is still missing."""
    x, y = _points(s)
    flat, over = np.column_stack([x, 0 * x]), np.column_stack([LINE, 0 * LINE])
    fit, own = np.full(len(LINE), y.mean()), np.full(len(x), y.mean())
    truth, cloud, seen = _truth(s), dots(np.column_stack([x, y]), 1), shown(s.trees, 70)
    math, grown = [], []
    for k in range(s.trees + 1):
        rest = y - own
        if k in seen:
            away, error = _away(s, fit), _unit(s) * float(np.sqrt(np.mean(rest**2)))
            pulls = [
                curve([a, a], [b, b + r], "bad", alpha=0.5, width=1)
                for a, b, r in zip(x, own, rest, strict=True)
            ]
            yield Frame(
                k,
                f"Sum of {k} trees. The next one is fitted to the red residuals."
                if k
                else "The initial model is the mean of all points.",
                [truth, *pulls, cloud, curve(LINE, fit, 0, width=2.5)],
                [
                    (number(away), _off(s)),
                    (number(error), "RMS error to the points"),
                ],
                {
                    "distance": {
                        "on held-out rows" if of_desk(s) else "to the true function": away,
                        "to the points": error,
                    }
                },
                {"Trees": f"{k} of {s.trees}"},
                BOX,
                math
                + [
                    equation(
                        "Mean squared error",
                        line("MSE = S/n", np.mean(rest**2), S=rest @ rest, n=len(x)),
                    )
                ],
                partial(_boosted_at, s, x, y, tuple(grown)),
            )
        if k == s.trees:
            return
        tree = last(grow(flat, rest, np.ones(len(x)), s.depth, 1, WIDE, lambda: (0,)))
        value = lambda leaf: rest[leaf].mean()  # noqa: B023, E731 - used in this round only
        fit = fit + s.rate * answers(tree, over, WIDE, value)
        given, old = answers(tree, flat, WIDE, value), own
        grown.append((tree, rest))
        own = own + s.rate * given
        i = int(np.abs(given).argmax())
        math = [
            about(
                equation(
                    f"Tree {k + 1}, point {i + 1}",
                    line("r = y - F_old", rest[i], y=y[i], F_old=old[i]),
                    note("h, mean residual of its leaf", given[i]),
                    line("F = F_old + ν*h", own[i], F_old=old[i], ν=s.rate, h=given[i]),
                ),
                (x[i], y[i]),
            )
        ]


OPENED = 40  # so many trees can be opened down to the points


def _boosted_at(s, points, y, grown, x, _):
    """Boosted trees at x: the leaf of every tree that x falls into, and the points in it."""
    x = float(np.clip(x, -WIDE, WIDE))
    leaves = []
    for tree, rest in grown:
        met = []

        def note_leaf(leaf, met=met):
            met.append(np.arange(len(points))[leaf])
            return len(met) - 1

        which = int(answers(tree, np.array([[x, 0.0]]), WIDE, note_leaf)[0])
        leaves.append((met[which], rest))
    heights = np.array([rest[leaf].mean() for leaf, rest in leaves])
    value = float(y.mean() + s.rate * heights.sum())
    open_ = set(_strongest(heights, OPENED))

    def below(t):
        if t - 1 not in open_:
            return []
        leaf, rest = leaves[t - 1]
        lead = f"Leaf of tree {t}: mean residual of its {len(leaf)} point{'s' * (len(leaf) > 1)}"
        each = [(int(i) + 1, rest[i]) for i in leaf]
        return [mean_of(lead, f"r_{t}", each, heights[t - 1])]

    mean = inside(
        line("mean(y)", y.mean()),
        mean_of("", "Y", enumerate(y, 1), y.mean(), below=lambda i: [_row(points, y, i)]),
    )
    pairs = ((t, s.rate, h) for t, h in enumerate(heights, 1))
    math = [
        terms(
            f"Curve at x = {number(x)}, sum over {len(grown)} trees",
            "ν*h_{}",
            pairs,
            ("F(x)", value),
            most=400,
            plus=mean,
            below=below,
        )
    ]
    strong = leaves[-1][0] if leaves else ()
    return _asked(x, value, math, np.column_stack([points, y]), strong)


DEGREE = Dial(
    "degree",
    "Polynomial degree",
    9,
    1,
    12,
    whole=True,
    most=25,
    why="beyond it the powers of x cannot be told apart in 16 digits",
)
BELIEVED = Dial("believed", "Assumed noise", 0.2, 0.01, 1, fine=True, least=0.0001, most=10)
MOST = Dial("most", "Initial penalty λ", 300, 1, 1000, fine=True, most=100000)
DRAWS = Dial("seed", "Seed of the five samples", 0, 0, 99, whole=True)

CURVES = Lab(
    "Regression and uncertainty",
    "One noisy dataset, six regression methods. Two of them also give an uncertainty band. The dashed line is the true function, which no method sees.",
    {
        "gp": Method(
            "Gaussian process",
            "A distribution over functions. Nearby inputs have correlated outputs, so the band is narrow at the data and wide where there is none.",
            gaussian_process,
            (
                Choice(
                    "kernel",
                    "Kernel",
                    {
                        "smooth": "RBF (smooth)",
                        "rough": "Exponential (rough)",
                        "again": "Periodic",
                    },
                ),
                Dial("length", "Length scale", 0.4, 0.05, 3, fine=True, least=0.005, most=100),
                Dial("period", "Period", 2.1, 0.2, 4),
                Dial("height", "Signal amplitude", 1, 0.1, 3),
                BELIEVED,
                DRAWS,
            ),
            asks="the curve at any x",
        ),
        "bayes": Method(
            "Bayesian regression",
            "A Gaussian prior on every polynomial coefficient. Each new point narrows the posterior.",
            bayes,
            (
                Dial("degree", "Polynomial degree", 5, 1, 12, whole=True),
                Dial("prior", "Width of the prior", 2, 0.1, 10, fine=True),
                BELIEVED,
                DRAWS,
            ),
            asks="the curve at any x",
        ),
        "ridge": Method(
            "Ridge",
            "Polynomial regression with an L2 penalty. The penalty decreases from step to step, so the fit goes from underfitting to overfitting.",
            ridge,
            (DEGREE, MOST),
            asks="the curve at any x",
        ),
        "lasso": Method(
            "Lasso",
            "The same with an L1 penalty. Most weights are exactly zero and enter the model one by one.",
            lasso,
            (DEGREE, MOST),
            asks="the curve at any x",
        ),
        "tube": Method(
            "Support vector regression",
            "Errors smaller than ε cost nothing. Only the points on or outside this tube, the support vectors, define the curve.",
            tube,
            (
                Dial("tube", "Tube half-width ε", 0.2, 0, 1),
                Dial("cost", "Penalty C", 10, 0.1, 100, fine=True, least=0.001, most=100000),
                Dial("narrow", "Kernel width γ", 3, 0.1, 50, fine=True, least=0.0001, most=5000),
            ),
            asks="the curve at any x",
        ),
        "boosting": Method(
            "Gradient boosting",
            "A sum of small trees. Each one is fitted to the residuals of the previous ones and added with a learning rate.",
            boosting,
            (
                Dial("trees", "Trees", 60, 1, 200, whole=True),
                Dial("depth", "Tree depth", 2, 1, 6, whole=True),
                Dial("rate", "Learning rate", 0.2, 0.01, 1, fine=True, most=3),
            ),
            asks="the curve at any x",
        ),
    },
    (
        Choice(
            "truth",
            "True function",
            {"wave": "Sine", "line": "Line", "bump": "Bump", "step": "Step"},
        ),
        Dial("rows", "Points", 25, 0, 80, whole=True),
        Dial("noise", "Noise", 0.2, 0, 1, most=5),
        Dial("gap", "Gap without points", 0.6, 0, 1.2),
        Dial("data_seed", "Seed of the points", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "Gaussian process with a gap",
            "The band closes around every new point and stays wide in the gap. Click to add a point inside the gap.",
            "gp",
        ),
        Example(
            "Length scale too short",
            "Each point only influences its close neighbourhood. Between the points the curve falls back to zero and the band opens.",
            "gp",
            {"length": 0.05},
        ),
        Example(
            "The lasso path",
            "As the penalty falls, the powers of x enter one by one. With ridge all of them are present from the start.",
            "lasso",
            {"gap": 0},
        ),
        Example(
            "Support vectors",
            "Only the ringed points matter. All others lie inside the tube and could be removed without changing the curve.",
            "tube",
            {"noise": 0.1, "gap": 0, "rows": 50},
        ),
        Example(
            "Boosting on a step function",
            "The red lines are the residuals. Trees fit a step well and approximate everything else with stairs.",
            "boosting",
            {"truth": "step", "gap": 0, "rows": 60},
        ),
        Example(
            "Learning rate above two",
            "Every tree leaves (1 − ν) times the residual it explains. With ν = 2.1 that part grows by a tenth with every tree instead of shrinking, and the fit leaves the picture.",
            "boosting",
            {"rate": 2.1},
        ),
    ),
    clicks="Click to add a point",
    own=True,
    equal=False,
)
