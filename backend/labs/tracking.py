"""Following a thing that is only seen now and then, and never exactly."""

import numpy as np

from core.told import about, equation, line, note, terms
from labs.lab import Dial, Example, Frame, Lab, Method, cells, dots, lines, number

R = 2.0
BOX = (-R, -R, R, R)
FIELDS = 40


def make(s):
    """The true way of the thing, and where it was seen: a row of nan when it was not."""
    rng = np.random.default_rng(s.data_seed)
    place, turn, way = rng.uniform(-1, 1, 2), rng.uniform(0, 2 * np.pi), []
    for _ in range(s.moments):
        turn += rng.normal() * s.turns
        # It turns back towards the middle when it comes near the edge.
        out = np.arctan2(-place[1], -place[0])
        if np.abs(place).max() > 1.3:
            turn += 0.6 * np.sin(out - turn)
        place = np.clip(place + 0.1 * np.array([np.cos(turn), np.sin(turn)]), -1.95, 1.95)
        way.append(place)
    way = np.array(way)
    seen = way + s.noise * rng.normal(size=way.shape)
    wild = rng.random(len(way)) < s.wild
    seen[wild] = rng.uniform(-R, R, (wild.sum(), 2))
    seen[rng.random(len(way)) < s.hidden] = np.nan
    if s.gap:
        middle = len(way) // 2
        seen[middle : middle + s.gap] = np.nan
    if np.isnan(seen[0]).any():
        seen[0] = way[0]
    return way, seen


def _frames(s, way, seen, steps):
    """steps yields for every moment: the guess, layers, a sentence, facts and equations."""
    guesses = []
    ok = ~np.isnan(seen).any(axis=1)
    for t, (guess, layers, say, facts, math) in enumerate(steps):
        guesses.append(guess)
        path = np.array(guesses)
        off = np.sqrt(((path - way[: t + 1]) ** 2).sum(axis=1))
        # Without a method: the last place at which the thing was seen.
        before = [seen[np.flatnonzero(ok[: k + 1])[-1]] for k in range(t + 1)]
        plain = np.sqrt(((np.array(before) - way[: t + 1]) ** 2).sum(axis=1))
        yield Frame(
            t,
            say
            if ok[t]
            else "No measurement at this time step. Only the prediction runs, and the uncertainty grows.",
            [
                *layers,
                lines([way[: t + 1]], "soft", dash=True),
                dots(seen[: t + 1][ok[: t + 1]], 1, alpha=0.75, size=0.8),
                lines([path], 0, width=2.5),
                dots([guess], 0, size=1.5),
                dots([way[t]], "ink", ring=True),
            ],
            [
                (number(float(off.mean())), "mean error so far"),
                (number(float(plain.mean())), "using the last measurement only"),
            ],
            {
                "position error": {
                    "this method": float(off[-1]),
                    "last measurement": float(plain[-1]),
                }
            },
            {"Measurements": f"{ok[: t + 1].sum()} of {t + 1}", **facts},
            BOX,
            math,
        )


def ellipse(middle, spread, size=2.0):
    turn = np.linspace(0, 2 * np.pi, 60)
    wide, ways = np.linalg.eigh(spread)
    return (
        middle
        + size
        * np.column_stack([np.cos(turn), np.sin(turn)])
        * np.sqrt(np.maximum(wide, 0))
        @ ways.T
    )


def model(s):
    """Place and speed: how they go on, how much chance comes in, and what is seen of them."""
    on = np.eye(4)
    on[0, 2] = on[1, 3] = 1
    chance = s.nimble**2 * np.kron([[0.25, 0.5], [0.5, 1]], np.eye(2)) + 1e-10 * np.eye(4)
    return on, chance, np.eye(2, 4), max(s.believed, 1e-3) ** 2 * np.eye(2)


def kalman(s):
    way, seen = make(s)
    on, chance, look, blur = model(s)

    def steps():
        state, spread = np.append(seen[0], [0, 0]), np.diag([1, 1, 0.05, 0.05]) * 1.0
        for t, sight in enumerate(seen):
            math = []
            if t:
                old, wide = state, spread
                state, spread = on @ state, on @ spread @ on.T + chance
                math.append(_predicted(old, wide, state, spread, chance))
            guess, given = state, spread
            before, gain = ellipse(state[:2], spread[:2, :2]), 0.0
            if not np.isnan(sight).any():
                pull = spread @ look.T @ np.linalg.inv(look @ spread @ look.T + blur)
                state = state + pull @ (sight - look @ state)
                spread, gain = (np.eye(4) - pull @ look) @ spread, float(pull[0, 0])
                math.append(_corrected(sight, guess, given, blur, pull, state, spread))
            layers = [
                lines([before], "soft", alpha=0.7, width=1),
                lines([ellipse(state[:2], spread[:2, :2])], 0, width=1.6),
            ]
            layers.append(lines([[state[:2], state[:2] + 3 * state[2:]]], 0, alpha=0.6, width=1.2))
            yield (
                state[:2].copy(),
                layers,
                "Gray: prediction. Blue: estimate after the measurement update.",
                {
                    "Kalman gain": f"{100 * gain:.0f} %",
                    "Width of the uncertainty": number(4 * np.sqrt(spread[0, 0])),
                },
                math,
            )

    yield from _frames(s, way, seen, steps())


def _predicted(old, wide, state, spread, chance):
    """Along x. Along y the same happens with other numbers, and the filter does not mix the two."""
    return equation(
        "Prediction, x",
        line("x_prior = x_old + v_old", state[0], x_old=old[0], v_old=old[2]),
        line(
            "P_prior = P_old + 2*C_old + V_old + Q",
            spread[0, 0],
            P_old=wide[0, 0],
            C_old=wide[0, 2],
            V_old=wide[2, 2],
            Q=chance[0, 0],
        ),
    )


def _corrected(sight, guess, given, blur, pull, state, spread):
    gain, prior = pull[0, 0], given[0, 0]
    return equation(
        "Measurement update, x",
        line("K = P_prior/(P_prior + R)", gain, P_prior=prior, R=blur[0, 0]),
        line("x = x_prior + K*(z - x_prior)", state[0], x_prior=guess[0], K=gain, z=sight[0]),
        line("P = (1 - K)*P_prior", spread[0, 0], K=gain, P_prior=prior),
    )


def _likely(far, s):
    """How well a sighting fits to places at these squared distances. Some sightings are simply wrong."""
    blur = max(s.believed, 1e-3)
    return (
        (1 - s.doubt) * np.exp(-far / (2 * blur**2)) / (2 * np.pi * blur**2)
        + s.doubt / (2 * R) ** 2
        + 1e-300
    )


def particles(s):
    way, seen = make(s)
    rng = np.random.default_rng(s.seed)

    def steps():
        n = s.particles
        place = seen[0] + max(s.believed, 1e-3) * rng.normal(size=(n, 2))
        speed = 0.15 * rng.normal(size=(n, 2))
        for t, sight in enumerate(seen):
            if t:
                push = s.nimble * rng.normal(size=(n, 2))
                place, speed = place + speed + push / 2, speed + push
            weight = np.ones(n) / n
            if not np.isnan(sight).any():
                weight = _likely(((place - sight) ** 2).sum(axis=1), s)
                weight /= weight.sum()
            guess, alive = weight @ place, 1 / (weight**2).sum()
            math = _weighed(sight, place, weight, guess, alive, s)
            some = slice(0, DRAWN)
            cloud = dots(
                place[some], 0, alpha=0.35, size=np.clip(np.sqrt(weight[some] * n), 0.35, 2.2) * 0.6
            )
            yield (
                guess,
                [cloud],
                "Every blue dot is a particle. Particles that fit the measurement are kept and copied, the others are dropped (resampling).",
                {"Effective particles": f"{alive:.0f} of {n}"},
                math,
            )
            # Drawn anew with one throw for all, so that good guesses are not lost by chance.
            who = np.minimum(
                np.searchsorted(weight.cumsum(), (rng.random() + np.arange(n)) / n), n - 1
            )
            place, speed = place[who], speed[who]

    yield from _frames(s, way, seen, steps())


DRAWN = 400  # so many particles are in the picture


def _weighed(sight, place, weight, guess, alive, s):
    """The heaviest particle, and what all of them say together."""
    top, math = int(weight.argmax()), []
    if not np.isnan(sight).any():
        far = float(((place[top] - sight) ** 2).sum())
        fit, blur = float(_likely(far, s)), max(s.believed, 1e-3)
        every = float(_likely(((place - sight) ** 2).sum(axis=1), s).sum())
        math.append(
            about(
                equation(
                    f"Likelihood and weight, particle {top + 1}",
                    line(
                        "d = (u - z_1)^2 + (v - z_2)^2",
                        far,
                        u=place[top, 0],
                        z_1=sight[0],
                        v=place[top, 1],
                        z_2=sight[1],
                    ),
                    line(
                        "L = (1 - ε)*exp(-d/(2*σ^2))/(2*pi*σ^2) + ε/16",
                        fit,
                        ε=s.doubt,
                        d=far,
                        σ=blur,
                    ),
                    line("w = L/S", weight[top], L=fit, S=every),
                ),
                *([place[top]] if top < DRAWN else []),
                sight,
            )
        )
    math.append(
        terms(
            "Estimate, first coordinate",
            "w_{}*x_{}",
            ((k + 1, weight[k], place[k, 0]) for k in range(len(weight))),
            ("x", guess[0]),
            most=12,
        )
    )
    math.append(
        equation(
            "Effective sample size",
            line("N_eff = 1/W", alive, W=float((weight**2).sum())),
            note("particles", len(weight)),
        )
    )
    return math


def hidden(s):
    """A hidden Markov model: the thing is in one of many fields. Forward, then back (Viterbi)."""
    way, seen = make(s)
    line = (np.arange(FIELDS) + 0.5) / FIELDS * 2 * R - R
    step = np.exp(-((line[:, None] - line) ** 2) / (2 * s.stride**2))
    step /= step.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore"):
        log_step = np.log(step)
    history = []

    def fits(sight):
        if np.isnan(sight).any():
            return np.ones((FIELDS, FIELDS))
        return _likely((line[:, None] - sight[0]) ** 2 + (line - sight[1]) ** 2, s)

    def steps():
        belief = np.full((FIELDS, FIELDS), 1 / FIELDS**2)
        best = np.zeros((FIELDS, FIELDS))
        for t, sight in enumerate(seen):
            fit, before = fits(sight), None
            if t:
                before, belief = belief, step.T @ belief @ step
                # The best way to every field, one direction after the other.
                first = best[:, None, :] + log_step[:, :, None]
                from_x, best = first.argmax(axis=0), first.max(axis=0)
                second = best[:, :, None] + log_step[None]
                from_y, best = second.argmax(axis=1), second.max(axis=1)
                history.append((from_x, from_y))
            come = belief
            belief = belief * fit
            whole = belief.sum()
            belief /= whole
            math = _filtered(before, step, come, fit, whole, belief)
            best = best + np.log(fit)
            guess = np.array([belief.sum(axis=1) @ line, belief.sum(axis=0) @ line])
            sure = belief[belief > 0]
            layers = [cells(np.sqrt(belief / belief.max()).T[::-1], BOX, alpha=0.75)]
            say = "The darker a cell, the higher the probability that the object is there."
            if t == len(seen) - 1:
                layers.append(lines([_back(best, history, line)], 4, width=2.2))
                say = "The yellow line is the most likely path given all measurements (Viterbi)."
            yield (
                guess,
                layers,
                say,
                {"Effective cells": f"{np.exp(-(sure * np.log(sure)).sum()):.0f} of {FIELDS**2}"},
                math,
            )

    yield from _frames(s, way, seen, steps())


def _filtered(before, step, come, fit, whole, belief):
    """The likeliest cell: where the probability in it comes from, and what the measurement makes of it."""
    i, j = np.unravel_index(belief.argmax(), belief.shape)
    math = []
    if before is not None:
        # Down one direction first. What is left is a sum over the cells of a column.
        column = before @ step[:, j]
        math.append(
            terms(
                f"Prediction for cell ({i + 1}, {j + 1})",
                "A_{}*b_{}",
                ((k + 1, step[k, i], column[k]) for k in range(len(column))),
                ("p_prior", come[i, j]),
                most=8,
            )
        )
    math.append(
        equation(
            f"Update of cell ({i + 1}, {j + 1})",
            line("p = L*p_prior/S", belief[i, j], L=fit[i, j], p_prior=come[i, j], S=whole),
        )
    )
    return math


def _back(best, history, line):
    i, j = np.unravel_index(best.argmax(), best.shape)
    path = [(i, j)]
    for from_x, from_y in reversed(history):
        middle = from_y[i, j]
        i, j = from_x[i, middle], middle
        path.append((i, j))
    return line[np.array(path[::-1])]


BELIEVED = Dial(
    "believed", "Assumed measurement noise", 0.15, 0.02, 1, fine=True, least=0.0001, most=100
)
NIMBLE = Dial(
    "nimble", "Assumed process noise", 0.05, 0.005, 0.3, fine=True, least=0.000001, most=10
)
DOUBT = Dial("doubt", "Assumed share of outliers", 0.05, 0, 0.5)

TRACKING = Lab(
    "Kalman and particle filters",
    "An object moves in the plane. Its position is measured with noise, sometimes not at all, and sometimes completely wrong. Three filters estimate where it is and how certain that is. The dashed line is the true path.",
    {
        "kalman": Method(
            "Kalman filter",
            "The state is a Gaussian over position and velocity. Each step predicts the next state and corrects it with the measurement. Optimal if the system is linear and all noise is Gaussian.",
            kalman,
            (BELIEVED, NIMBLE),
        ),
        "particles": Method(
            "Particle filter",
            "Many random samples of the state move independently, and those that fit the measurements survive. It can represent any distribution, so an outlier does not pull all of them away.",
            particles,
            (
                Dial("particles", "Particles", 800, 20, 3000, whole=True),
                BELIEVED,
                NIMBLE,
                DOUBT,
                Dial("seed", "Seed of the method", 0, 0, 99, whole=True),
            ),
        ),
        "hidden": Method(
            "Hidden Markov model",
            "The plane is divided into 1600 cells with an exact probability for each. It has no velocity in its state. At the end, the Viterbi algorithm finds the most likely path.",
            hidden,
            (Dial("stride", "Assumed step length", 0.1, 0.05, 0.5, fine=True), BELIEVED, DOUBT),
        ),
    },
    (
        Dial("moments", "Time steps", 60, 10, 100, whole=True),
        Dial("noise", "Measurement noise", 0.15, 0, 0.6, most=5),
        Dial("hidden", "Share of missing measurements", 0.1, 0, 0.8),
        Dial("wild", "Share of outliers", 0, 0, 0.4),
        Dial("gap", "Time steps without measurements", 0, 0, 30, whole=True),
        Dial("turns", "Change of direction", 0.2, 0, 1),
        Dial("data_seed", "Seed of the path", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "Noisy measurements",
            "Each measurement is noisy, but the filter has a motion model. Its estimate is smoother and closer to the true path than the measurements.",
            "kalman",
            {"noise": 0.25, "believed": 0.25},
        ),
        Example(
            "Missing measurements",
            "No measurement for 15 time steps. The filter extrapolates, and its uncertainty grows until the object is visible again.",
            "kalman",
            {"gap": 15, "hidden": 0},
        ),
        Example(
            "Outliers",
            "A fifth of the measurements is completely wrong. A Kalman filter would jump each time. The particle filter has outliers in its measurement model.",
            "particles",
            {"wild": 0.2, "doubt": 0.2},
        ),
        Example(
            "Most likely path (Viterbi)",
            "Every cell has its own probability. In the last step the yellow path is computed from all measurements at once.",
            "hidden",
            {"wild": 0.1, "doubt": 0.1},
        ),
        Example(
            "An overconfident filter",
            "The process noise is assumed to be almost zero, so the filter trusts its motion model and ignores new measurements. Its error is more than twice that of the last measurement alone. This is called filter divergence.",
            "kalman",
            {"nimble": 1e-05},
        ),
    ),
)
