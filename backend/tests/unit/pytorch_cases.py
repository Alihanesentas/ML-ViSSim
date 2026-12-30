"""Networks of the app with weights and data by chance: what they answer, and all their slopes.

`record_pytorch.py` calculates the same with PyTorch and `pytorch_numbers.py` keeps its numbers.
A case gives what both need, and then the answers of the app.
"""

from types import SimpleNamespace

import numpy as np

CASES = {}


def case(what):
    CASES[what.__name__] = what
    return what


def numbers(answers) -> list[float]:
    """Four sums over everything a case answers, each with other shares. If one of its values is
    wrong, or in the wrong place, they are all different."""
    flat = np.concatenate([np.ravel(np.asarray(part, dtype=float)) for part in answers])
    places = np.arange(1, flat.size + 1)
    return [float(flat @ np.cos(places * way)) for way in (0.7, 1.9, 2.3, 3.1)]


def _shaken(values, rng, much=0.3):
    """Layers often begin with zeros, and a wrong slope could hide behind them."""
    for one in values:
        one.data = one.data + much * rng.normal(size=one.data.shape)


def _slopes(values):
    return [one.slope for one in values]


def _reader(kind):
    from labs import memory

    rng = np.random.default_rng(1)
    net = {"rnn": memory.Plain, "lstm": memory.Lstm, "gru": memory.Gru}[kind](6, rng)
    values = net.weights + net.out
    _shaken(values, rng)
    x, y = rng.normal(size=(2, 5, 40))
    said, states = net.read(x)
    ((said - y) ** 2).mean().back()
    return (x, y, [one.data for one in values]), [said.data, states, *_slopes(values)]


@case
def rnn():
    return _reader("rnn")


@case
def lstm():
    return _reader("lstm")


@case
def gru():
    return _reader("gru")


@case
def transformer():
    from models.transformer import Shape, Transformer

    given, answers, rng = [], [], np.random.default_rng(2)
    for network in (True, False):
        shape = Shape(symbols=9, places=12, layers=2, heads=2, width=16, network=network)
        net = Transformer(shape)
        w = net.begin(rng) + 0.05 * rng.normal(size=net.count)
        words, asked = rng.integers(0, 9, (4, 13)), rng.random((4, 12)) < 0.6
        loss, slope = net.slope(w, words, asked)
        given.append((net.parts(w), words, asked, network))
        answers += [[loss], net.read(w, words[:, :-1]).logits, *net.parts(slope).values()]
    return given, answers


@case
def digits():
    """The three networks for digits: small windows, full layers, straight borders."""
    from labs import digits as lab

    rng, given, answers = np.random.default_rng(3), [], []
    x, y = rng.random((6, 64)), rng.integers(0, 10, 6)
    settings = SimpleNamespace(windows=4, wide=3, neurons=7)
    for kind in (lab.Convolution, lab.Full, lab.Straight):
        net = kind(settings, rng)
        _shaken(net.weights, rng)
        out = net(x)
        (-out.log_chances()[np.arange(6), y].mean()).back()
        given.append((kind.__name__, x, y, [w.data for w in net.weights]))
        answers += [out.data, *_slopes(net.weights)]
    return given, answers


@case
def flat():
    """Full layers in one row of weights, as the labs that cut, hold or fool networks use them."""
    from labs.flat import Flat, chances

    rng = np.random.default_rng(4)
    net, x, y = Flat((3, 5, 4, 10), rng), rng.normal(size=(6, 3)), rng.integers(0, 10, 6)
    seen = net.through(x)
    pull = (chances(seen[-1]) - np.eye(10)[y]) / 6
    answers = [seen[-1], net.slopes(seen, pull), net.slopes(seen, pull, "input")]
    return (net.shapes, net.w, x, y), answers


@case
def harm():
    """What cutting a connection costs, and the table that holds important weights."""
    from labs import forgetting, pruning
    from labs.flat import Flat

    rng = np.random.default_rng(5)
    net, x = Flat((3, 4, 10), rng), rng.normal(size=(6, 3))
    kept, pruning.data = pruning.data, lambda: (x, None, None, None)
    try:
        lost = pruning.by_harm(net, None)
    finally:
        pruning.data = kept
    table = forgetting.Digits.bends(SimpleNamespace(), net, x, "rows")
    return (net.shapes, net.w, x), [lost, table]


@case
def fooled():
    from labs import fooled
    from labs.flat import Flat

    rng = np.random.default_rng(6)
    net, x, y = Flat((3, 4, 10), rng), rng.normal(size=(6, 3)), rng.integers(0, 10, 6)
    return (net.shapes, net.w, x, y), [fooled.downhill(net, x, y, None)]


@case
def realnvp():
    from labs import making

    rng = np.random.default_rng(7)
    net = making.Flow(5, 7, rng)
    _shaken(net.weights, rng)
    x = rng.normal(size=(6, 2))
    return (x, [[w.data for w in part.weights] for part in net.parts]), [net.likely(x)]


@case
def vae():
    from labs import making

    rng = np.random.default_rng(8)
    net, x, noise = making.Coder(2, 8, rng), *rng.normal(size=(2, 6, 2))
    drawn, apart, _codes = net.loss(x, noise, 0.5)
    (drawn + apart).back()
    given = x, noise, [w.data for w in net.weights]
    return given, [[drawn.data], [apart.data], *_slopes(net.weights)]


@case
def denoiser():
    from models.denoiser import Denoiser

    rng = np.random.default_rng(9)
    net = Denoiser((16, 16), 3)
    w = net.begin(rng, np.float64) + 0.1 * rng.normal(size=net.count)
    x, time, noise = rng.normal(size=(9, 2)), rng.random(9), rng.normal(size=(9, 2))
    loss, slope = net.slope(w, x, time, noise)
    return (net.sizes, w, x, time, noise), [[loss], slope]


@case
def rivals():
    """The three losses of the two networks, and the penalty on the steepness."""
    from models.rivals import Discriminator
    from services.gan.gan_service import RULES

    rng, given, answers = np.random.default_rng(10), [], []
    for waves, name in ((0, "wgan"), (2, "wgan"), (1, "classic"), (1, "saturating")):
        net = Discriminator((9, 8), waves)
        w = net.begin(rng, np.float64) + 0.1 * rng.normal(size=net.count)
        real, made = rng.normal(size=(2, 7, 2))
        both = np.concatenate([real, made])
        out = net.run(w, net.look(both))
        parts = RULES[name][0](*np.split(out[-1][0][:, 0], 2))
        pull = np.concatenate([slope for _loss, slope in parts])[:, None] / 7
        steep, more = net.penalty(w, real)
        out_made = net.run(w, net.look(made))
        loss, slope = RULES[name][1](out_made[-1][0][:, 0])
        given.append((net.sizes, waves, name, w, real, made))
        answers += [[sum(lost.mean() for lost, _slope in parts)], net.back(w, out, pull)]
        answers += [[steep], more, loss, net.way_back(w, made, out_made, slope[:, None])]
    return given, answers


@case
def alike():
    """SimCLR on a circle, t-SimCNE on the plane, VICReg."""
    from labs import alike as lab

    rng = np.random.default_rng(11)
    z, answers = rng.normal(size=(12, 2)), []
    for rule in (lab.on_the_circle, lab.on_the_plane, lab.keep_the_spread):
        loss, slope = rule(z)
        answers += [[loss], slope]
    return z, answers


@case
def lesson():
    """What a student learns from the answers of a teacher."""
    from labs import teacher
    from labs.flat import chances

    mine, right = np.random.default_rng(12).normal(size=(2, 5, 10))
    return (mine, right), [teacher.lesson(mine, chances(right / 4.0), 4.0)]


@case
def maml():
    """The slope through a step of learning, with its second derivatives."""
    from labs import quick

    rng, many = np.random.default_rng(13), quick.Many
    w = np.stack([many.begin(rng) for _ in range(3)])
    x = rng.uniform(-5, 5, (3, 10))
    y = np.sin(x)
    first, then = (x[:, :5], y[:, :5]), (x[:, 5:], y[:, 5:])
    after = many.slopes(w - quick.STEP * many.slopes(w, *first), *then)
    answers = [after, quick.through_the_step(w, after, *first)]
    return (many.shapes, quick.STEP, w, first, then), answers


@case
def words():
    from labs import meaning

    rng = np.random.default_rng(14)
    word, near, others = *rng.normal(size=(2, 4, 5)), rng.normal(size=(4, 3, 5))
    loss, *slopes = meaning.slopes(word, near, others)
    return (word, near, others), [[loss], *slopes]


@case
def ties():
    """The graph network: two layers over the ties, with the slopes of its loss."""
    from labs.slopes import value

    rng = np.random.default_rng(15)
    some = rng.random((8, 8)) < 0.4
    tied = (some | some.T | np.eye(8, dtype=bool)).astype(float)
    kind = rng.integers(0, 3, 8)
    first, second = value(rng.normal(size=(8, 5))), value(rng.normal(size=(5, 3)))
    many = np.sqrt(tied.sum(axis=1))
    smooth = value(tied / many / many[:, None])
    told = (smooth @ ((smooth @ first).tanh() @ second)).log_chances()
    (-told[np.arange(8), kind].mean()).back()
    return (tied, kind, first.data, second.data), [told.data, first.slope, second.slope]


@case
def ppo():
    from labs import world
    from labs.slopes import value

    rng = np.random.default_rng(16)
    new, old, better = value(rng.normal(size=20) / 3), rng.normal(size=20) / 3, rng.normal(size=20)
    loss = world.clipped(new, old, better, 0.2)
    loss.back()
    return (new.data, old, better), [[loss.data], new.slope]


@case
def equations():
    """The networks for equations: values, first and second derivatives, and slopes through them."""
    from services.physics.network import Network, Scales

    rng = np.random.default_rng(17)
    net, x = Network(2, 7, 2, 2), rng.uniform(-1, 1, (1, 9, 2))
    theta = net.start(3)[None]
    middles, sizes = rng.normal(size=(1, 1, 2)), rng.uniform(0.5, 2, (1, 1, 2))
    scales = Scales(np.array([-1.0, -2.0]), np.array([1.5, 2.0]), middles, sizes)
    orders = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]
    found, back = net.forward(theta, x, frozenset(orders), scales)
    shares = {one: rng.normal(size=(1, 9, 2)) for one in orders}
    given = net.sizes, theta[0], x[0], scales, orders, [shares[one][0] for one in orders]
    return given, [*(found[one] for one in orders), back(shares)]


@case
def deeponet():
    from labs import operator

    rng = np.random.default_rng(18)
    net = operator.DeepONet(rng, 1.0)
    _shaken([net.shift], rng)
    pushes = rng.normal(size=(3, len(operator.EYES)))
    right = rng.normal(size=(3, len(operator.T)))
    said = net(pushes)
    ((said - right) ** 2).mean().back()
    parts = [[w.data for w in part.weights] for part in (net.branch, net.trunk)]
    given = parts, net.shift.data, pushes / operator.USUAL, net.places, right
    return given, [said.data, *_slopes(net.weights)]


@case
def flowing():
    """A layer that flows, solved by Runge–Kutta, and one layer after the other."""
    from labs.flow import Way

    rng, given, answers = np.random.default_rng(19), [], []
    x = rng.normal(size=(5, 3))
    for flows in (True, False):
        way = Way(flows, 3, 6, 4, rng)
        _shaken(way.weights, rng, 0.1)
        end = way.through(x)[-1]
        ((end @ way.line + way.shift) ** 2).mean().back()
        parts = [[w.data for w in part.weights] for part in way.parts]
        given.append((flows, x, parts, way.line.data, way.shift.data))
        answers += [end.data, *_slopes(way.weights)]
    return given, answers


@case
def curve():
    """The small network of the first page."""
    from models.activations import ACTIVATIONS
    from models.network import _cost, _predict, _slope

    rng, given, answers = np.random.default_rng(20), [], []
    x, y = rng.normal(size=(2, 12))
    for name in ("tanh", "sigmoid", "softplus"):
        w, bend = rng.normal(size=13), ACTIVATIONS[name]
        given.append((name, w, x, y))
        answers += [_predict(w, x, bend), [_cost(w, x, y, bend, 0.1)], _slope(w, x, y, bend, 0.1)]
    return given, answers


@case
def adafactor():
    """Twelve steps with slopes by chance, large at first and then small."""
    from models.activations import ACTIVATIONS
    from services.networks.optimizers import Steps
    from services.networks.training_service import Net, Plan

    plan, net = Plan((5, 4), optimizer="adafactor", rate=0.1), Net((5, 4), ACTIVATIONS["tanh"])
    rng = np.random.default_rng(21)
    slopes = rng.normal(size=(12, net.count)) * np.geomspace(3, 0.01, 12)[:, None]
    begin = w = rng.normal(size=net.count)
    steps, way = Steps(plan, net, 12), []
    for slope in slopes:
        way.append(w := steps(w, lambda _, slope=slope: slope))
    shapes = [part.shape for pair in net.parts(begin) for part in pair]
    return (shapes, begin, slopes), way
