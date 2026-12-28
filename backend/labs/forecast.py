"""A series of numbers that goes on, and three ways to say how."""

import numpy as np

from core.errors import InvalidInput
from labs.lab import Choice, Dial, Example, Frame, Lab, Method, band, curve, dots, number, percent

SEASON = 12
SURE = 1.959963984540054  # 95 of 100 lie within so many spreads of a Gaussian


def make(s):
    """The whole series: a trend, a season, and chance that echoes from one moment to the next."""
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
    first = max(3 * SEASON, round(0.6 * s.moments))
    if first + ahead > s.moments:
        raise InvalidInput("The series is too short to look so far ahead")
    room = 0.12 * np.ptp(y) + 0.5
    box = (0, float(y.min() - room), s.moments - 1, float(y.max() + room))
    errors, plain, inside = [], [], []
    for step, now in enumerate(range(first, s.moments - ahead + 1)):
        past, truth, when = y[:now], y[now : now + ahead], np.arange(now, now + ahead)
        guess, unsure, say, facts = method(past, ahead)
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
                curve(np.arange(now - 1, s.moments), y[now - 1 :], "soft", dash=True),
                curve(np.arange(now), past, "ink", width=1.8),
                curve(from_now, np.append(past[-1], guess), 0, width=2.6),
                dots(np.column_stack([when, truth]), 1, size=0.8),
            ],
            [
                (number(np.mean(errors)), "off on average, over all its forecasts"),
                (number(np.mean(plain)), "off by saying the same as a season ago"),
            ],
            {"off now": {"this method": errors[-1], "a season ago": plain[-1]}},
            {"Truth within the band": f"{percent(float(np.mean(inside)))}, 95 % wanted", **facts},
            box,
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


def go_on(past, at, off, lags, p, ahead):
    """The forecast of an ARIMA model, and how unsure it is so many moments ahead."""
    echo, shocks = -np.convolve(np.append(1, -at[1 : p + 1]), lags)[1:], at[p + 1 :]
    series, chance, weight = list(past), list(off), []
    for h in range(ahead):
        before = np.array(series[::-1][: len(echo)])
        shock = sum(b * chance[-1 - j] for j, b in enumerate(shocks) if j < len(chance))
        series.append(at[0] + echo[: len(before)] @ before + shock)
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
        guess, unsure = go_on(past, at, off, lags, s.p, ahead)
        size = len(off) * np.log(off @ off / len(off) + 1e-300) + 2 * (at.size + 1)
        names = [f"echo {i + 1}" for i in range(s.p)] + [f"shock {i + 1}" for i in range(s.q)]
        said = ", ".join(f"{n} {number(v)}" for n, v in zip(names, at[1:], strict=True))
        return (
            guess,
            unsure,
            "It has found from the past how much of a value and of a surprise lives on, and lets both go on from here.",
            {"Found": said or "only a constant", "AIC": f"{size:.1f}".replace("-", "−")},
        )

    yield from _frames(s, method)


# ---- Exponential smoothing


def smooth(y, many):
    """Level, slope and season after the last moment, and all surprises, for many settings at once."""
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
        (level,), (slope,), (season,), (off,) = smooth(past, found[None])
        steps = np.arange(1, ahead + 1)
        guess = level + steps * slope + season[(len(past) + steps - 1) % SEASON]
        # How much of one surprise is still in the forecast j moments later.
        j = np.arange(1, ahead)
        still = np.append(1, found[0] + found[1] * j + found[2] * (j % SEASON == 0))
        unsure = np.sqrt((off**2).mean() * np.cumsum(still**2))
        return (
            guess,
            unsure,
            "It keeps a level, a slope and twelve numbers for the season. Every new value corrects all of them a little.",
            {"Weight for the level": number(found[0]), "for the slope": number(found[1]),
             "for the season": number(found[2])},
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
            "One straight line and a few waves are laid through all of the past, and drawn on from there.",
            {"Rise in a season": number(found[1]), "Echo it does not see": number(
                float(off[1:] @ off[:-1] / (off @ off)))},
        )  # fmt: skip

    yield from _frames(s, method)


FORECAST = Lab(
    "What comes next",
    "A series goes on, and at every moment a method says how, from the past alone. The blue band should hold the truth 95 times in 100. The dashed line is what really came.",
    {
        "arima": Method(
            "ARIMA",
            "Takes differences until the series stands still. What is left is explained by its own last values (p) and by the last surprises (q).",
            arima,
            (
                Dial("p", "Last values (p)", 1, 0, 4, whole=True),
                Dial("d", "Differences (d)", 0, 0, 2, whole=True),
                Dial("q", "Last surprises (q)", 0, 0, 3, whole=True),
                Choice("seasonal", "Difference to the last season", {"yes": "Yes", "no": "No"}),
            ),
        ),
        "smoothing": Method(
            "Exponential smoothing (Holt–Winters)",
            "Keeps a level, a slope and a season, and corrects them with every new value. What is long ago counts less and less.",
            smoothing,
            (
                Choice("weights", "Weights of what is new", {"found": "Found from the past", "set": "As set below"}),
                Dial("level", "For the level", 0.4, 0, 1),
                Dial("slope", "For the slope, as a part of that", 0.1, 0, 1),
                Dial("again", "For the season, of the rest", 0.2, 0, 1),
            ),
        ),
        "regression": Method(
            "Line and waves (least squares)",
            "Believes that the rule never changes: a straight line and waves that repeat every season. The whole past counts the same.",
            regression,
            (Dial("waves", "Waves in a season", 3, 0, 6, whole=True),),
        ),
    },
    (
        Dial("moments", "Moments", 120, 72, 180, whole=True),
        Dial("ahead", "How far to look ahead", 12, 1, 24, whole=True),
        Dial("trend", "Rise in a season", 0.6, -2, 2),
        Dial("season", "Strength of the season", 1.5, 0, 4),
        Dial("noise", "Chance", 0.4, 0.05, 2),
        Dial("echo", "Echo of chance", 0.7, 0, 0.98),
        Dial("jump", "A sudden jump late in the series", 0, -5, 5),
        Dial("data_seed", "Seed of the series", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "A year ahead",
            "The model takes the difference to the last season and finds how long chance echoes. The band grows fast at first and then hardly any more, because every echo dies away.",
            "arima",
        ),
        Example(
            "The world changes",
            "Late in the series everything jumps up by 4. Holt–Winters follows within a few moments, because what is new counts most. Compare it with the line and waves, which believe in one rule for ever.",
            "smoothing",
            {"jump": 4, "ahead": 6},
        ),
        Example(
            "Too sure of itself",
            "Chance echoes for a long time here, and the straight line knows nothing of that. Its band should hold the truth 95 times in 100 and holds it far less often.",
            "regression",
            {"echo": 0.95},
        ),
        Example(
            "When the rule is right",
            "Without an echo the series is just what this method believes in: a line, waves and pure chance. Now nothing else is needed, and the band keeps its word.",
            "regression",
            {"echo": 0},
        ),
    ),
    equal=False,
)  # fmt: skip
