"""Calculates the cases of `pytorch_cases.py` with PyTorch and writes `pytorch_numbers.py`.

pip install torch==2.16.0
cd backend && python -m tests.unit.record_pytorch
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import MultivariateNormal, Normal, kl_divergence

sys.path.insert(0, str(Path(__file__).parent))

from pytorch_cases import CASES, numbers

HERE = Path(__file__).parent


def plain(array):
    return torch.tensor(np.array(array, dtype=float))


def free(array):
    return plain(array).requires_grad_()


def with_slopes(loss, *values):
    loss.backward()
    return [value.grad for value in values]


def layers(w, shapes, x, bend):
    """Full layers whose weights lie in one row."""
    at = 0
    for k, (a, b) in enumerate(shapes):
        end = at + a * b
        x = F.linear(x, w[at:end].reshape(a, b).T, w[end : end + b])
        at = end + b
        if k < len(shapes) - 1:
            x = bend(x)
    return x


def pairs(sizes):
    return list(zip(sizes, sizes[1:], strict=False))


def tables(parts, x, bend=torch.tanh):
    """Full layers whose weights lie in a list: a table and a shift for every layer."""
    for k in range(0, len(parts), 2):
        x = F.linear(x, parts[k].T, parts[k + 1])
        if k < len(parts) - 2:
            x = bend(x)
    return x


def reader(kind):
    def record(given):
        x, y, values = given
        x, y, size = plain(x)[..., None], plain(y), 6
        net = {"rnn": nn.RNN, "lstm": nn.LSTM}[kind](1, size, batch_first=True)
        # PyTorch has the gates in another order, and a second shift that is not needed.
        order = np.concatenate([np.arange(k * size, (k + 1) * size) for k in (0, 1, 3, 2)])
        order = order if kind == "lstm" else np.arange(size)
        table, shift, out, last = (plain(one) for one in values)
        with torch.no_grad():
            net.weight_ih_l0[:] = table[:1].T[order]
            net.weight_hh_l0[:] = table[1:].T[order]
            net.bias_ih_l0[:] = shift[order]
            net.bias_hh_l0[:] = 0
        out.requires_grad_(), last.requires_grad_()
        states, _ = net(x)
        said = F.linear(states, out.T, last)[..., 0]
        F.mse_loss(said, y).backward()
        back = np.argsort(order)
        both = torch.cat([net.weight_ih_l0.grad.T, net.weight_hh_l0.grad.T])[:, back]
        return [said, states, both, net.bias_ih_l0.grad[back], out.grad, last.grad]

    return record


def gru(given):
    """After Cho (2014). The cell of PyTorch multiplies by the reset gate at another place."""
    x, y, values = given
    x, values = plain(x), [free(one) for one in values]
    gates, shift, new, by, out, last = values
    state, states, size = torch.zeros(len(x), 6), [], 6
    for now in x.T[..., None]:
        z, r = torch.sigmoid(torch.cat([now, state], 1) @ gates + shift).split(size, 1)
        fresh = torch.tanh(torch.cat([now, r * state], 1) @ new + by)
        state = z * fresh + (1 - z) * state
        states.append(state)
    states = torch.stack(states, 1)
    said = (states @ out + last)[..., 0]
    return [said, states, *with_slopes(F.mse_loss(said, plain(y)), *values)]


def transformer(given):
    answers = []
    for parts, words, asked, network in given:
        p = {name: free(part) for name, part in parts.items()}

        def even(x, name, p=p):
            return F.layer_norm(x, (16,), p[name][0], p[name][1], 1e-5)

        def full(x, name, p=p):
            return F.linear(x, p[name][:-1].T, p[name][-1])

        z = p["symbols"][torch.tensor(words[:, :-1])] + p["places"][:12]
        for k in range(2):
            asks = (even(z, f"even {k}") @ p[f"ask {k}"]).reshape(4, 12, 3, 2, 8)
            seen = F.scaled_dot_product_attention(*asks.permute(2, 0, 3, 1, 4), is_causal=True)
            z = z + seen.transpose(1, 2).reshape(4, 12, 16) @ p[f"tell {k}"]
            if network:
                z = z + full(F.relu(full(even(z, f"even network {k}"), f"in {k}")), f"out {k}")
        said = even(z, "even end") @ p["read"]
        loss = F.cross_entropy(said[torch.tensor(asked)], torch.tensor(words[:, 1:][asked]))
        slopes = with_slopes(loss, *p.values())
        answers += [loss[None], said, *slopes]
    return answers


def digits(given):
    answers = []
    for kind, x, y, values in given:
        x, values = plain(x), [free(one) for one in values]
        if kind == "Convolution":
            maps, shift, *values = values
            seen = F.conv2d(x.reshape(-1, 1, 8, 8), maps.T.reshape(4, 1, 3, 3), shift, padding=1)
            x = F.max_pool2d(F.relu(seen), 2).permute(0, 2, 3, 1).flatten(1)
            said = tables(values, x)
            values = [maps, shift, *values]
        else:
            said = tables(values, x)
        answers += [said, *with_slopes(F.cross_entropy(said, torch.tensor(y)), *values)]
    return answers


def flat(given):
    shapes, w, x, y = given
    w, x = free(w), free(x)
    said = layers(w, shapes, x, torch.tanh)
    return [said, *with_slopes(F.cross_entropy(said, torch.tensor(y)), w, x)]


def harm(given):
    """The bend of a softmax loss without the bend of the network itself (Gauss and Newton)."""
    shapes, w, x = given
    w, x = plain(w), plain(x)
    moves = torch.autograd.functional.jacobian(lambda v: layers(v, shapes, x, torch.tanh), w)
    sure = torch.softmax(layers(w, shapes, x, torch.tanh), 1)
    bend = torch.diag_embed(sure) - sure[:, :, None] * sure[:, None]
    table = torch.einsum("nkp,nkl,nlq->pq", moves, bend, moves) / len(x)
    return [torch.diag(table) * w**2 / 2, table]


def fooled(given):
    shapes, w, x, y = given
    x = free(x)
    loss = F.cross_entropy(layers(plain(w), shapes, x, torch.tanh), torch.tensor(y))
    return [torch.sign(with_slopes(loss, x)[0])]


def realnvp(given):
    x, parts = given
    parts = [[plain(one) for one in part] for part in parts]

    def through(place):
        half = [place[:1], place[1:]]
        for k, part in enumerate(parts):
            much, shift = tables(part, half[k % 2]).split(1)
            half[1 - k % 2] = half[1 - k % 2] * torch.exp(1.5 * torch.tanh(much)) + shift
        return torch.cat(half)

    bell = MultivariateNormal(torch.zeros(2), torch.eye(2))
    found = []
    for place in plain(x):
        moves = torch.autograd.functional.jacobian(through, place)
        found.append(bell.log_prob(through(place)) + torch.linalg.slogdet(moves).logabsdet)
    return [torch.stack(found)]


def vae(given):
    x, noise, values = given
    x, noise, values = plain(x), plain(noise), [free(one) for one in values]
    middle, wide = tables(values[:6], x).split(2, 1)
    spread = torch.exp(2 * torch.tanh(wide))
    drawn = tables(values[6:], middle + spread * noise)
    best = Normal(x, 0.5).log_prob(x)
    lost = (best - Normal(drawn, 0.5).log_prob(x)).sum() / len(x)
    apart = kl_divergence(Normal(middle, spread), Normal(0.0, 1.0)).sum() / len(x)
    slopes = with_slopes(lost + apart, *values)
    return [lost[None], apart[None], *slopes]


def waves(x, count):
    turns = (x[:, :, None] * 1.5 * 2.0 ** torch.arange(count)).flatten(1)
    return [x, torch.sin(turns), torch.cos(turns)]


def denoiser(given):
    sizes, w, x, time, noise = given
    w, turns = free(w), plain(time)[:, None] * torch.pi / 2 * 2.0 ** torch.arange(6)
    place, *around = waves(plain(x), 3)
    seen = torch.cat([place, torch.sin(turns), torch.cos(turns), *around], 1)
    loss = F.mse_loss(layers(w, pairs(sizes), seen, F.silu), plain(noise))
    return [loss[None], *with_slopes(loss, w)]


def rivals(given):
    answers = []
    for sizes, count, name, w, real, made in given:
        w, real, made, right = free(w), free(real), free(made), torch.ones(7)

        def told(x, w=w, sizes=sizes, count=count):
            return layers(w, pairs(sizes), torch.cat(waves(x, count), 1), F.silu)[:, 0]

        cross = F.binary_cross_entropy_with_logits
        if name == "wgan":
            loss = told(made).mean() - told(real).mean()
        else:
            loss = cross(told(real), right) + cross(told(made), 0 * right)
        (slope,) = torch.autograd.grad(loss, w)
        (steep,) = torch.autograd.grad(told(real).sum(), real, create_graph=True)
        price = ((steep.norm(dim=1) - 1) ** 2).mean()
        (more,) = torch.autograd.grad(price, w)
        each = {
            "wgan": lambda x: -x,
            "classic": lambda x: F.softplus(-x),
            "saturating": lambda x: -F.softplus(x),
        }[name](told(made))
        (pull,) = torch.autograd.grad(each.sum(), made)
        answers += [loss[None], slope, price[None], more, each, pull]
    return answers


def alike(given):
    many = len(given)
    itself, partner = torch.eye(many, dtype=bool), torch.arange(many).roll(many // 2)

    def circle(z):
        z = F.normalize(z, dim=1)
        return F.cross_entropy((z @ z.T / 0.5).masked_fill(itself, -torch.inf), partner)

    def plane(z):
        near = -torch.log1p(torch.cdist(z, z) ** 2)
        return F.cross_entropy(near.masked_fill(itself, -torch.inf), partner)

    def spread(z):
        halves = z.chunk(2)
        loss = ((halves[0] - halves[1]) ** 2).sum(1).mean()
        for half in halves:
            table = torch.cov(half.T)
            own = torch.diag(table)
            loss = loss + F.relu(1 - torch.sqrt(own + 1e-4)).sum()
            loss = loss + 0.5 * (table - torch.diag(own)).pow(2).sum()
        return loss

    answers = []
    for rule in (circle, plane, spread):
        z = free(given)
        loss = rule(z)
        answers += [loss[None], *with_slopes(loss, z)]
    return answers


def lesson(given):
    mine, right = free(given[0]), plain(given[1])
    soft, wanted = F.log_softmax(mine / 4, 1), F.log_softmax(right / 4, 1)
    loss = F.kl_div(soft, wanted, log_target=True, reduction="batchmean") * 16
    return with_slopes(loss, mine)


def maml(given):
    shapes, rate, w, first, then = given

    def lost(w, x, y):
        return F.mse_loss(layers(w, shapes, plain(x)[:, None] / 2.5, torch.tanh)[:, 0], plain(y))

    after, through = [], []
    for k, begin in enumerate(w):
        begin = free(begin)
        (slope,) = torch.autograd.grad(
            lost(begin, first[0][k], first[1][k]), begin, None, True, True
        )
        moved = begin - rate * slope
        loss = lost(moved, then[0][k], then[1][k])
        after.append(torch.autograd.grad(loss, moved, retain_graph=True)[0])
        through.append(torch.autograd.grad(loss, begin)[0])
    return [torch.stack(after), torch.stack(through)]


def words(given):
    word, near, others = given = [free(one) for one in given]
    known = F.logsigmoid((word * near).sum(1))
    strange = F.logsigmoid(-torch.einsum("ik,ijk->ij", word, others)).sum(1)
    loss = -(known + strange)
    slopes = with_slopes(loss.sum(), *given)
    return [loss.mean()[None], *slopes]


def ties(given):
    tied, kind, first, second = given
    first, second, many = free(first), free(second), plain(tied).sum(1) ** -0.5
    smooth = torch.diag(many) @ plain(tied) @ torch.diag(many)
    said = smooth @ torch.tanh(smooth @ first) @ second
    slopes = with_slopes(F.cross_entropy(said, torch.tensor(kind)), first, second)
    return [F.log_softmax(said, 1), *slopes]


def ppo(given):
    new, old, better = free(given[0]), plain(given[1]), plain(given[2])
    ratio = torch.exp(new - old)
    loss = -torch.min(ratio * better, torch.clamp(ratio, 0.8, 1.2) * better).mean()
    return [loss[None], *with_slopes(loss, new)]


def equations(given):
    sizes, theta, x, scales, orders, shares = given
    w, x = free(theta), free(x)
    lows, highs = plain(scales.lows), plain(scales.highs)
    seen = (x - (lows + highs) / 2) / ((highs - lows) / 2)
    said = layers(w, pairs(sizes), seen, torch.tanh)
    said = said * plain(scales.sizes)[0] + plain(scales.middles)[0]
    found = []
    for one in orders:
        values = said.unbind(1)
        for way, count in enumerate(one):
            for _ in range(count):
                values = [
                    torch.autograd.grad(v.sum(), x, create_graph=True)[0][:, way] for v in values
                ]
        found.append(torch.stack(values, 1))
    total = sum((a * plain(b)).sum() for a, b in zip(found, shares, strict=True))
    return [*found, *torch.autograd.grad(total, w)]


def deeponet(given):
    parts, shift, pushes, places, right = given
    branch, trunk = ([free(one) for one in part] for part in parts)
    shift = free(shift)
    much, shapes = tables(branch, plain(pushes)), tables(trunk, plain(places))
    said = much @ shapes.T / np.sqrt(shapes.shape[1]) + shift
    return [said, *with_slopes(F.mse_loss(said, plain(right)), *branch, *trunk, shift)]


def flowing(given):
    answers = []
    for flows, x, parts, line, shift in given:
        parts = [[free(one) for one in part] for part in parts]
        x, line, shift, h = plain(x), free(line), free(shift), 1 / 4

        def field(x, t, parts=parts):
            return tables(parts[0], torch.cat([x, torch.full((len(x), 1), t)], 1))

        for k in range(4):
            if flows:
                t = k * h
                a = field(x, t)
                b = field(x + a * h / 2, t + h / 2)
                c = field(x + b * h / 2, t + h / 2)
                x = x + h / 6 * (a + 2 * b + 2 * c + field(x + h * c, t + h))
            else:
                x = x + tables(parts[k], x)
        loss = ((x @ line + shift) ** 2).mean()
        answers += [x, *with_slopes(loss, *(w for part in parts for w in part), line, shift)]
    return answers


def curve(given):
    answers = []
    for name, w, x, y in given:
        w, x, y = free(w), plain(x), plain(y)
        steep, shift, much, last = w.split([4, 4, 4, 1])
        said = getattr(F, name)(x[:, None] * steep + shift) @ much + last
        loss = F.mse_loss(said, y) / 2 + 0.05 * (w**2).sum()
        answers += [said, loss[None], *with_slopes(loss, w)]
    return answers


def adafactor(given):
    """The step of PyTorch is a part of the length of a layer. A least length far above it makes
    that part 0.1 everywhere."""
    shapes, begin, slopes = given
    sizes = [int(np.prod(shape)) for shape in shapes]
    parts = [
        free(one.reshape(shape))
        for one, shape in zip(plain(begin).split(sizes), shapes, strict=True)
    ]
    rule, way = torch.optim.Adafactor(parts, lr=1e-3, eps=(None, 100.0), weight_decay=0), []
    for slope in slopes:
        for part, one in zip(parts, plain(slope).split(sizes), strict=True):
            part.grad = one.reshape(part.shape)
        rule.step()
        way.append(torch.cat([part.detach().flatten() for part in parts]))
    return way


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    ways = {**globals(), "rnn": reader("rnn"), "lstm": reader("lstm")}
    lines = [
        '"""Written by `record_pytorch.py`: what PyTorch 2.16.0 gives for the cases of',
        '`pytorch_cases.py`, as the four sums of `numbers`."""',
        "",
        "PYTORCH_NUMBERS = {",
    ]
    for name, what in CASES.items():
        given, ours = what()
        theirs = [one.detach().numpy() for one in ways[name](given)]
        far = max(
            np.abs(np.asarray(a) - b).max() / max(np.abs(b).max(), 1e-300)
            for a, b in zip(ours, theirs, strict=True)
        )
        print(f"{name}: largest difference {far:.1e}")
        lines += [f'    "{name}": [', *(f"        {v!r}," for v in numbers(theirs)), "    ],"]
    (HERE / "pytorch_numbers.py").write_text("\n".join([*lines, "}", ""]), encoding="utf-8")
