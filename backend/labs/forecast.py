"""A series of numbers that goes on, and three ways to say how."""

import numpy as np

from core.errors import InvalidInput
from core.told import equation, line, terms
from labs.lab import (
    Choice,
    Dial,
    Example,
    Frame,
    Lab,
    Method,
    band,
    curve,
    dots,
    number,
    of_desk,
    percent,
)

SEASON = 12  # moments. Also in a table: then it is a season of twelve rows
MOST_GIVEN = 240  # the newest rows of a table
SURE = 1.959963984540054  # 95 of 100 lie within so many spreads of a Gaussian


def make(s):
    """The whole series: a trend, a season, and chance that echoes from one moment to the next."""
    if of_desk(s):
        return of_desk(s).x[-MOST_GIVEN:, 0]
    rng, time = np.random.default_rng(s.data_seed), np.arange(s.moments)
    turn = 2 * np.pi * time / SEASON
    season = np.sin(turn) + 0.45 * np.cos(2 * turn)
    push, echo = s.noise * rng.normal(size=s.moments), np.zeros(s.moments)
    for t in time:
        echo[t] = push[t] + (s.echo * echo[t - 1] if t else 0)
    jump = s.jump * (time >= 0.75 * s.moments)
    return 5 + s.trend * time / SEASON + s.season * season + echo + jump


def _frames(s, method):
    """method(past, ahead) gives what comes next, how unsure it is, a sentence and facts."""
    y, ahead = make(s), s.ahead
    moments = len(y)
    first = max(3 * SEASON, round(0.6 * moments))
    if first + ahead > moments:
        raise InvalidInput(f"A series needs at least {first + ahead} rows, and this has {moments}")
    room = 0.12 * np.ptp(y) + (0 if of_desk(s) else 0.5)
    box = (0, float(y.min() - room), moments - 1, float(y.max() + room))
    errors, plain, inside = [], [], []
    for step, now in enumerate(range(first, moments - ahead + 1)):
        past, truth, when = y[:now], y[now : now + ahead], np.arange(now, now + ahead)
        guess, unsure, say, facts, math = method(past, ahead)
        again = past[now - SEASON + np.arange(ahead) % SEASON]
        errors.append(np.abs(guess - truth).mean())
        plain.append(np.abs(again - truth).mean())
        inside.append((np.abs(guess - truth) <= SURE * unsure).mean())
        from_now = np.append(now - 1, when)
        yield Frame(
            step,
            say,
            [
                band(from_now, np.append(past[-1], guess - SURE * unsure),
                     np.append(past[-1], guess + SURE * unsure)),
                curve(np.arange(now - 1, moments), y[now - 1 :], "soft", dash=True),
                curve(np.arange(now), past, "ink", width=1.8),
                curve(from_now, np.append(past[-1], guess), 0, width=2.6),
                dots(np.column_stack([when, truth]), 1, size=0.8),
            ],
            [
                (number(np.mean(errors)), "mean absolute error of all forecasts"),
                (number(np.mean(plain)), "error of the seasonal naive forecast"),
            ],
            {"error of this forecast": {"this method": errors[-1], "seasonal naive": plain[-1]}},
            {"Inside the 95 % interval": f"{percent(float(np.mean(inside)))}", **facts},
            box,
            [
                *math,
                equation(
                    "95 % interval one step ahead",
                    line("y_low = y - z*σ", guess[0] - SURE * unsure[0], y=guess[0], z=SURE, σ=unsure[0]),
                    line("y_high = y + z*σ", guess[0] + SURE * unsure[0], y=guess[0], z=SURE, σ=unsure[0]),
                ),
            ],
        )  # fmt: skip


# ---- ARIMA


def backwards(d: int, seasonal: bool) -> np.ndarray:
    """(1 − B)^d (1 − B¹²) written out, where B means one moment before."""
    out = np.ones(1)
    for _ in range(d):
        out = np.convolve(out, [1, -1])
    return np.convolve(out, np.append(1, [0] * (SEASON - 1) + [-1])) if seasonal else out


def surprises(w, many, p, q):
    """What each of many settings (constant, p echoes, q shocks) did not expect, moment by moment."""
    known = np.column_stack(
        [np.ones(len(w) - p), *(w[p - i : len(w) - i] for i in range(1, p + 1))]
    )
    left = w[p:] - many[:, : p + 1] @ known.T
    shocks = many[:, p + 1 :]
    for t in range(1, left.shape[1]) if q else ():
        back = min(q, t)
        left[:, t] -= (shocks[:, :back] * left[:, t - back : t][:, ::-1]).sum(axis=1)
    return left


def _calm(numbers) -> bool:
    """Whether what is multiplied by these numbers again and again dies away."""
    return not len(numbers) or np.abs(np.roots(np.append(1, -np.asarray(numbers)))).max() < 0.9999


def fit(w, p, q, start=None, rounds=60):
    """The settings with the smallest squared surprises (Levenberg–Marquardt)."""
    at = np.zeros(1 + p + q) if start is None else start
    if start is None:
        at[0] = w.mean()
    off = surprises(w, at[None], p, q)[0]
    cost, brake = off @ off, 1e-3
    for _ in range(rounds):
        small = 1e-6 * np.eye(at.size)
        both = surprises(w, np.concatenate([at + small, at - small]), p, q)
        slope = (both[: at.size] - both[at.size :]).T / 2e-6
        bend, pull = slope.T @ slope, slope.T @ off
        for _ in range(12):
            hold = brake * np.diag(np.diag(bend) + 1e-9)
            new = at - np.linalg.lstsq(bend + hold, pull, rcond=None)[0]
            if _calm(new[1 : p + 1]) and _calm(-new[p + 1 :]):
                off_new = surprises(w, new[None], p, q)[0]
                if off_new @ off_new < cost:
                    break
            brake *= 4
        else:
            break
        gain, at, off = cost - off_new @ off_new, new, off_new
        cost, brake = off @ off, brake / 10
        if gain <= 1e-13 * cost:
            break
    return at, off


def go_on(past, at, off, lags, p, ahead, told=None):
    """The forecast of an ARIMA model, and how unsure it is so many moments ahead.

    `told` is a list that gets the terms of the first moment, for the equations."""
    echo, shocks = -np.convolve(np.append(1, -at[1 : p + 1]), lags)[1:], at[p + 1 :]
    series, chance, weight = list(past), list(off), []
    for h in range(ahead):
        before = np.array(series[::-1][: len(echo)])
        shock = sum(b * chance[-1 - j] for j, b in enumerate(shocks) if j < len(chance))
        series.append(at[0] + echo[: len(before)] @ before + shock)
        if told is not None and h == 0:
            told += [
                line(f"a_{i + 1}*y_{i + 1}", a * v, **{f"a_{i + 1}": a, f"y_{i + 1}": v})
                for i, (a, v) in enumerate(zip(echo, before, strict=False))
                if a
            ]
            told += [
                line(
                    f"θ_{j + 1}*e_{j + 1}",
                    b * chance[-1 - j],
                    **{f"θ_{j + 1}": b, f"e_{j + 1}": chance[-1 - j]},
                )
                for j, b in enumerate(shocks)
                if j < len(chance)
            ]
        chance.append(0.0)
        # What one surprise of today still does h moments later.
        still = sum(a * weight[h - 1 - i] for i, a in enumerate(echo) if i < h)
        weight.append(1.0 if h == 0 else still + (shocks[h - 1] if h <= len(shocks) else 0.0))
    freedom = max(len(off) - at.size, 1)
    return np.array(series[len(past) :]), np.sqrt(
        off @ off / freedom * np.cumsum(np.square(weight))
    )


def arima(s):
    lags, at = backwards(s.d, s.seasonal == "yes"), None

    def method(past, ahead):
        nonlocal at
        w = np.convolve(past, lags, "valid")
        at, off = fit(w, s.p, s.q, at, 60 if at is None else 4)
        parts = []
        guess, unsure = go_on(past, at, off, lags, s.p, ahead, parts)
        size = len(off) * np.log(off @ off / len(off) + 1e-300) + 2 * (at.size + 1)
        names = [f"AR {i + 1}" for i in range(s.p)] + [f"MA {i + 1}" for i in range(s.q)]
        said = ", ".join(f"{n} {number(v)}" for n, v in zip(names, at[1:], strict=True))
        return (
            guess,
            unsure,
            "The coefficients are estimated from the past and extrapolate the last values and errors.",
            {"Estimated": said or "constant only", "AIC": f"{size:.1f}".replace("-", "−")},
            [
                equation(
                    "Forecast one step ahead (y_i, e_i: value and error i steps back)",
                    line("c", at[0]),
                    parts,
                    total=("y", guess[0]),
                ),
                equation(
                    "Fit",
                    line(
                        "σ = sqrt(S/(n - k))",
                        unsure[0],
                        S=off @ off,
                        n=len(off),
                        k=len(off) - max(len(off) - at.size, 1),
                    ),
                    line("AIC = n*log(S/n) + 2*(k + 1)", size, n=len(off), S=off @ off, k=at.size),
                ),
            ],
        )

    yield from _frames(s, method)


# ---- Exponential smoothing


def smooth(y, many, before=None):
    """Level, slope and season after the last moment, and all surprises, for many settings at once.

    `before` is a table that gets what the first setting knew before the last moment."""
    a, b, c = many.T
    first, second = y[:SEASON].mean(), y[SEASON : 2 * SEASON].mean()
    rise = (second - first) / SEASON
    level = np.full(len(many), first + rise * (SEASON - 1) / 2)
    slope = np.full(len(many), rise)
    middle = first + rise * (np.arange(SEASON) - (SEASON - 1) / 2)
    season = np.tile(y[:SEASON] - middle, (len(many), 1))
    off = np.empty((len(many), len(y) - SEASON))
    for t in range(SEASON, len(y)):
        k = t % SEASON
        off[:, t - SEASON] = miss = y[t] - level - slope - season[:, k]
        if before is not None and t == len(y) - 1:
            before.update(l_old=level[0], b_old=slope[0], s_old=season[0, k])
        level, slope = level + slope + a * miss, slope + b * miss
        season[:, k] += c * miss
    return level, slope, season, off


def best_weights(y):
    """The three weights with the smallest squared surprises, on a grid that gets finer."""
    middle, wide = np.array([0.5, 0.5, 0.5]), 0.5
    for _ in range(5):
        line = np.linspace(-1, 1, 7) * wide
        parts = np.stack([one.ravel() for one in np.meshgrid(line, line, line)], axis=1) + middle
        parts = np.clip(parts, 0, 1)
        off = smooth(y, _apart(parts))[3]
        middle, wide = parts[(off**2).sum(axis=1).argmin()], wide / 3
    return _apart(middle[None])[0]


def _apart(parts):
    """The slope may follow no faster than the level, and level and season share what is new."""
    return np.column_stack(
        [parts[:, 0], parts[:, 0] * parts[:, 1], (1 - parts[:, 0]) * parts[:, 2]]
    )


def smoothing(s):
    found, when = None, 0

    def method(past, ahead):
        nonlocal found, when
        if s.weights == "set":
            found = _apart(np.array([[s.level, s.slope, s.again]]))[0]
        elif found is None or len(past) >= when + SEASON:
            found, when = best_weights(past), len(past)
        old = {}
        (level,), (slope,), (season,), (off,) = smooth(past, found[None], old)
        steps = np.arange(1, ahead + 1)
        guess = level + steps * slope + season[(len(past) + steps - 1) % SEASON]
        # How much of one surprise is still in the forecast j moments later.
        j = np.arange(1, ahead)
        still = np.append(1, found[0] + found[1] * j + found[2] * (j % SEASON == 0))
        unsure = np.sqrt((off**2).mean() * np.cumsum(still**2))
        a, b, c = found
        next_ = season[len(past) % SEASON]
        math = [
            equation(
                "Update with the last observation",
                line("e = y_t - (l_old + b_old + s_old)", off[-1], y_t=past[-1], **old),
                line(
                    "l = l_old + b_old + α*e",
                    level,
                    l_old=old["l_old"],
                    b_old=old["b_old"],
                    α=a,
                    e=off[-1],
                ),
                line("b = b_old + β*e", slope, b_old=old["b_old"], β=b, e=off[-1]),
                line(
                    "s = s_old + γ*e",
                    season[(len(past) - 1) % SEASON],
                    s_old=old["s_old"],
                    γ=c,
                    e=off[-1],
                ),
            ),
            equation(
                "Forecast one step ahead",
                line("l", level),
                line("b", slope),
                line("s_next", next_),
                total=("y", guess[0]),
            ),
        ]
        return (
            guess,
            unsure,
            "Level, trend and twelve seasonal values. Every new observation updates all of them a little.",
            {"Smoothing α (level)": number(found[0]), "β (trend)": number(found[1]),
             "γ (season)": number(found[2])},
            math,
        )  # fmt: skip

    yield from _frames(s, method)


# ---- Least squares


def table(time, waves):
    """A constant, the time, and waves that repeat with the season."""
    turn = 2 * np.pi * time[:, None] * np.arange(1, waves + 1) / SEASON
    # The sixth sine is 0 at every moment.
    return np.column_stack([np.ones(len(time)), time / SEASON, np.cos(turn), np.sin(turn[:, :5])])


def regression(s):
    def method(past, ahead):
        now = len(past)
        x, new = table(np.arange(now), s.waves), table(np.arange(now, now + ahead), s.waves)
        inverse = np.linalg.inv(x.T @ x)
        found = inverse @ x.T @ past
        off = past - x @ found
        spread = off @ off / (now - x.shape[1])
        return (
            new @ found,
            np.sqrt(spread * (1 + np.einsum("ij,jk,ik->i", new, inverse, new))),
            "A linear trend and a few sine waves are fitted to the whole past and extrapolated.",
            {"Trend per season": number(found[1]), "Autocorrelation it ignores": number(
                float(off[1:] @ off[:-1] / (off @ off)))},
            [
                terms("Forecast one step ahead", "β_{}*x_{}", ((j, b, v) for j, (b, v) in enumerate(zip(found, new[0], strict=True))),
                      ("y", new[0] @ found)),
                equation(
                    "Prediction error",
                    line("σ = sqrt(S/(n - k)*(1 + h))", np.sqrt(spread * (1 + new[0] @ inverse @ new[0])),
                         S=off @ off, n=now, k=x.shape[1], h=new[0] @ inverse @ new[0]),
                ),
            ],
        )  # fmt: skip

    yield from _frames(s, method)


FORECAST = Lab(
    "Time series forecasting",
    "At every time step the method forecasts the next values from the past only. The blue band is the 95 % prediction interval. The dashed line shows the actual values.",
    {
        "arima": Method(
            "ARIMA",
            "Differencing makes the series stationary. The rest is modelled by its own last values (AR, p) and the last forecast errors (MA, q).",
            arima,
            (
                Dial("p", "AR order p", 1, 0, 4, whole=True),
                Dial("d", "Differencing d", 0, 0, 2, whole=True),
                Dial("q", "MA order q", 0, 0, 3, whole=True),
                Choice("seasonal", "Seasonal differencing", {"yes": "Yes", "no": "No"}),
            ),
        ),
        "smoothing": Method(
            "Exponential smoothing (Holt–Winters)",
            "Tracks level, trend and season, and updates them with every observation. Older data has exponentially decreasing weight.",
            smoothing,
            (
                Choice("weights", "Smoothing parameters", {"found": "Estimated from the past", "set": "As set below"}),
                Dial("level", "α (level)", 0.4, 0, 1),
                Dial("slope", "β, relative to α", 0.1, 0, 1),
                Dial("again", "γ, relative to 1 − α", 0.2, 0, 1),
            ),
        ),
        "regression": Method(
            "Trend and Fourier terms (least squares)",
            "Assumes a fixed linear trend and a fixed seasonal pattern. All past data has the same weight.",
            regression,
            (Dial("waves", "Fourier terms", 3, 0, 6, whole=True),),
        ),
    },
    (
        Dial("moments", "Time steps", 120, 72, 180, whole=True),
        Dial("ahead", "Forecast horizon", 12, 1, 24, whole=True),
        Dial("trend", "Trend per season", 0.6, -2, 2),
        Dial("season", "Seasonal amplitude", 1.5, 0, 4),
        Dial("noise", "Noise", 0.4, 0.05, 2),
        Dial("echo", "Autocorrelation of the noise", 0.7, 0, 0.98),
        Dial("jump", "Level shift late in the series", 0, -5, 5),
        Dial("data_seed", "Seed of the series", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "Seasonal ARIMA",
            "The model takes seasonal differences and estimates the autocorrelation of the rest. The interval widens quickly at first and then levels off, because the autocorrelation decays.",
            "arima",
        ),
        Example(
            "Level shift",
            "Late in the series the level jumps up by 4. Holt–Winters adapts within a few time steps because recent data has the highest weight. Compare it with the least squares fit, which assumes a constant pattern.",
            "smoothing",
            {"jump": 4, "ahead": 6},
        ),
        Example(
            "Intervals that are too narrow",
            "The noise is strongly autocorrelated, and the least squares model ignores that. Its 95 % interval contains the actual value far less often than 95 % of the time.",
            "regression",
            {"echo": 0.95},
        ),
        Example(
            "When the assumptions hold",
            "Without autocorrelation the series is exactly what this model assumes: trend, season and white noise. The interval now has the correct coverage.",
            "regression",
            {"echo": 0},
        ),
    ),
    equal=False,
    own=True,
)  # fmt: skip
