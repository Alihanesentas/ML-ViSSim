"""The equations of a step from the shape into the noise, and back, for the first point."""

from core.told import equation, line


def noised(part, before, fresh, after, t):
    """One step into the noise. `part` is a[t]/a[t - 1]."""
    rows = [
        line(
            f"x_{j + 1} = sqrt(q)*u_{j + 1} + sqrt(1 - q)*ε_{j + 1}",
            after[j],
            **{"q": part, f"u_{j + 1}": before[j], f"ε_{j + 1}": fresh[j]},
        )
        for j in (0, 1)
    ]
    lead = f"Point 1, step {t}: a share q of its square stays, the rest is new noise ε"
    return [equation(lead, rows)]


def denoised(now, then, most, spread, x, seen, guess, noise, fresh, after, t):
    """One step back: the guess of the clean point, the noise in it, and the next place."""
    clean, left, rows = [], [], []
    for j in (0, 1):
        i = j + 1
        text = f"g_{i} = min(max((u_{i} - sqrt(1 - a)*ε_{i})/sqrt(a), -K), K)"
        names = {f"u_{i}": x[j], f"ε_{i}": seen[j], "a": now, "K": most}
        clean.append(line(text, guess[j], **names))
        text = f"n_{i} = (u_{i} - sqrt(a)*g_{i})/sqrt(1 - a)"
        left.append(line(text, noise[j], **{f"u_{i}": x[j], f"g_{i}": guess[j], "a": now}))
        names = {f"g_{i}": guess[j], f"n_{i}": noise[j], "b": then}
        if fresh is None:
            text = f"x_{i} = sqrt(b)*g_{i} + sqrt(1 - b)*n_{i}"
        else:
            text = f"x_{i} = sqrt(b)*g_{i} + sqrt(max(1 - b - σ^2, 0))*n_{i} + σ*ξ_{i}"
            names |= {"σ": spread, f"ξ_{i}": fresh[j]}
        rows.append(line(text, after[j], **names))
    found = [
        equation(
            f"Point 1 at t = {t}: predicted clean point, from the noise ε that the network sees",
            clean,
        ),
        equation("Noise that belongs to this prediction", left),
    ]
    if fresh is not None:
        text = "σ = sqrt((1 - b)/(1 - a)*(1 - a/b))"
        found.append(equation("Size of the new noise ξ (DDPM)", line(text, spread, a=now, b=then)))
    return [*found, equation("Next position: the same mixture with less noise", rows)]
