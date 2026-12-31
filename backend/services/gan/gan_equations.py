"""The equations of a step of the two networks, with the numbers of that step."""

import numpy as np

from core.told import equation, largest, line, terms

# The loss of one answer a, for real points, for generated ones, and for the generator.
TEXTS = {
    "classic": ("log(1 + exp(-{}))/n", "log(1 + exp({}))/n", "log(1 + exp(-{}))/n"),
    "saturating": ("log(1 + exp(-{}))/n", "log(1 + exp({}))/n", "-log(1 + exp({}))/n"),
    "wgan": ("-{}/n", "{}/n", "-{}/n"),
}


def _soft(z):
    return np.logaddexp(0, z)


VALUES = {
    "classic": (lambda a: _soft(-a), _soft, lambda a: _soft(-a)),
    "saturating": (lambda a: _soft(-a), _soft, lambda a: -_soft(a)),
    "wgan": (lambda a: -a, lambda a: a, lambda a: -a),
}


def _mean(loss, which, answers, letter, lead, name):
    answers = np.asarray(answers, dtype=float)
    parts = VALUES[loss][which](answers) / len(answers)
    text = TEXTS[loss][which]
    rows = [
        line(text.format(f"{letter}_{i}"), one, **{f"{letter}_{i}": a, "n": len(answers)})
        for i, (a, one) in enumerate(zip(answers, parts, strict=True), 1)
    ]
    total = parts.sum()
    return equation(lead, largest(rows, 4, total), total=(name, total)), total


def played(plan, last: dict) -> list[dict]:
    """The losses of the last step, with the answers they were calculated from."""
    what = "score" if plan.loss == "wgan" else "output before the sigmoid"
    real, r = _mean(
        plan.loss, 0, last["real"], "a", f"Discriminator loss, real points: a is its {what}", "R"
    )
    made, m = _mean(
        plan.loss, 1, last["made"], "b", f"Discriminator loss, generated points: {what} b", "M"
    )
    if plan.loss == "wgan":
        text, names = "D = R + M + λ*P", {"λ": plan.penalty, "P": last["steep"]}
        lead = "Discriminator loss with the gradient penalty P, the mean of (|gradient| - 1)^2"
        total = r + m + plan.penalty * last["steep"]
    else:
        text, names, lead, total = "D = R + M", {}, "Discriminator loss", r + m
    lost, _ = _mean(
        plan.loss,
        2,
        last["against"],
        "c",
        f"Generator loss: {what} c for new generated points",
        "G",
    )
    return [real, made, equation(lead, line(text, total, R=r, M=m, **names)), lost]


def one_point(plan, g, noise, answer) -> list[dict]:
    """The first generated point: the last layer of the generator, and what is said about it."""
    net = plan.generator
    weights, shifts = (np.asarray(part, dtype=float) for part in net.parts(g)[-1])
    hidden = net.run(g, noise[:1])[-2][0][0].astype(float)
    ends = hidden @ weights + shifts
    pairs = [
        terms(
            f"Generated point 1, coordinate x_{j + 1}: output layer of the generator",
            f"h_{{}}*{'uv'[j]}_{{}}",
            zip(hidden, weights[:, j], strict=True),
            (f"x_{j + 1}", ends[j]),
            4,
            plus=line(f"s_{j + 1}", shifts[j]),
        )
        for j in (0, 1)
    ]
    if plan.loss == "wgan":
        said = line("score", answer)
    else:
        said = line("p = 1/(1 + exp(-z))", 1 / (1 + np.exp(-float(answer))), z=answer)
    return [*pairs, equation("What the discriminator says about it", said)]
