"""The equations of a network after an epoch: the answer for one point, its loss, and the last step.

Everything here was already there: the outputs of the layers, and what the last step of the epoch
was calculated with (`Steps.kept`). Nothing is trained or estimated for the page.
"""

import numpy as np

from core.told import about, equation, inside, line, note, terms
from models.activations import sigmoid
from services.networks.features import seen as features_of

FEW = 8  # neurons of a layer that are written out


def told(net, plan, w: np.ndarray, seen, last: dict | None) -> list[dict]:
    math = _forward(net, w, seen)
    if last is not None:
        math.append(_step(net, plan, last))
    return math


def _forward(net, w, seen) -> list[dict]:
    """Point 1 of the training set, from the last hidden layer to its loss."""
    x, y = seen.x[:1], int(seen.y[0])
    outputs, layers = [out[0] for out in net.outputs(w, x)], net.parts(w)
    weights, shifts = layers[-1]
    hidden, z = outputs[-2], outputs[-1][0]
    before = outputs[-3] if len(outputs) > 2 else features_of(x, net.features)[0]
    into, shift = layers[-2]
    rows = []
    for j in np.argsort(-np.abs(weights[:, 0] * hidden), kind="stable")[:FEW]:
        row = line(
            f"w_{j + 1}*h_{j + 1}",
            weights[j, 0] * hidden[j],
            **{f"w_{j + 1}": weights[j, 0], f"h_{j + 1}": hidden[j]},
        )
        row = about(row, layer=len(net.sizes) - 2, neuron=j)
        rows.append((j, inside(row, *_neuron(net, j, before, into[:, j], shift[j], hidden[j]))))
    rows = [row for _, row in sorted(rows, key=lambda one: one[0])]
    rest = float(z - shifts[0] - sum(row["value"] for row in rows))
    if len(hidden) > FEW:
        rows.append(note(f"{len(hidden) - FEW} more terms", rest))
    chance = float(sigmoid(z))
    loss = float(np.logaddexp(0, -z if y else z))
    return [
        equation("Output neuron, training point 1", rows, line("b", shifts[0]), total=("z", z)),
        equation(
            "Prediction and loss (cross-entropy)",
            line("p = 1/(1 + exp(-z))", chance, z=z),
            line(f"L = log(1 + exp({'-' if y else ''}z))", loss, z=z),
            note("label y", y),
        ),
    ]


def _neuron(net, j, before, weights, shift, out) -> list[dict]:
    """One hidden neuron: its sum, and what the activation makes of it."""
    into = float(before @ weights + shift)
    one = terms(
        "",
        "u_{}*x_{}",
        ((k + 1, u, v) for k, (u, v) in enumerate(zip(weights, before, strict=True))),
        ("s", into - shift),
        most=FEW,
    )
    one["rows"].append(line("c", shift))
    one["total"] = {"text": f"s_{j + 1}", "value": into}
    name, bend = f"s_{j + 1}", net.activation
    # A typed-in activation can be any formula, so it is only named.
    end = line(f"h_{j + 1} = a(s_{j + 1})", out)
    if not bend.own:
        end = line(f"h_{j + 1} = {bend.text}({name})", out, **{name: into})
    return [one, equation("Activation", end)]


def _step(net, plan, last) -> dict:
    """The last step of the epoch for one weight: that of the neuron whose weight is largest."""
    into = net.sizes[-2]
    k = int(np.abs(last["w"][-into - 1 : -1]).argmax())
    return about(_moved(net, plan, last, k), layer=len(net.sizes) - 2, neuron=k)


def _moved(net, plan, last, k) -> dict:
    into = net.sizes[-2]
    at = net.count - into - 1 + k
    old, new, slope = (float(last[name][at]) for name in ("w", "new", "slope"))
    rate = last["rate"]
    lead = f"Last step of the epoch, output weight {k + 1}"
    before, after = (
        {
            name: float(np.broadcast_to(v, last["w"].shape)[at])
            for name, v in memory.items()
            if np.size(v) > 1
        }
        for memory in last["memory"]
    )
    if plan.optimizer == "sgd":
        return equation(lead, line("w = w_old - η*g", new, w_old=old, η=rate, g=slope))
    speeds = [float(np.broadcast_to(v, last["w"].shape)[at]) for v in last["speed"]]
    sizes = [float(np.broadcast_to(v, last["w"].shape)[at]) for v in last["size"]]
    if plan.optimizer == "momentum":
        return equation(
            lead,
            line("v = 0.9*v_old + g", speeds[1], v_old=speeds[0], g=slope),
            line("w = w_old - η*v", new, w_old=old, η=rate, v=speeds[1]),
        )
    if plan.optimizer == "adam":
        t = last["taken"]
        mean, size = speeds[1] / (1 - 0.9**t), sizes[1] / (1 - 0.999**t)
        return equation(
            lead,
            line("m = 0.9*m_old + 0.1*g", speeds[1], m_old=speeds[0], g=slope),
            line("s = 0.999*s_old + 0.001*g^2", sizes[1], s_old=sizes[0], g=slope),
            line("m_hat = m/(1 - 0.9^t)", mean, m=speeds[1], t=t),
            line("s_hat = s/(1 - 0.999^t)", size, s=sizes[1], t=t),
            line(
                "w = w_old - η*m_hat/(sqrt(s_hat) + ε)",
                new, w_old=old, η=rate, m_hat=mean, s_hat=size, ε=1e-8,
            ),
        )  # fmt: skip
    if plan.optimizer in ("adagrad", "rmsprop"):
        old_size, size = before.get("squares", 0.0), after["squares"]
        text = "s = s_old + g^2" if plan.optimizer == "adagrad" else "s = 0.9*s_old + 0.1*g^2"
        return equation(
            lead,
            line(text, size, s_old=old_size, g=slope),
            line("w = w_old - η*g/(sqrt(s) + ε)", new, w_old=old, η=rate, g=slope, s=size, ε=1e-8),
        )
    return equation(
        lead,
        line("g", slope),
        line("w = w_old + Δ", new, w_old=old, Δ=new - old),
        note("learning rate", rate),
    )
