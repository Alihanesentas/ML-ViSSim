"""Networks that read a signal step by step and have to remember."""

from copy import copy
from functools import partial

import numpy as np

from core.told import equation, largest, line
from labs.lab import (
    Asked,
    Choice,
    Dial,
    Example,
    Frame,
    Lab,
    Method,
    cells,
    curve,
    dots,
    lines,
    number,
    shown,
    words,
)
from labs.slopes import Adam, Value, joined

LONG = 40  # moments in every signal
MANY = 24  # signals to learn from
BOX = (0, -3.6, LONG - 1, 1.6)


def signals(task: str, gap: int, many: int, rng):
    """What goes in and what should come out: (signals, moments) each."""
    if task == "wave":
        speed, turn = rng.uniform(0.25, 0.7, (many, 1)), rng.uniform(0, 2 * np.pi, (many, 1))
        whole = np.sin(speed * np.arange(LONG + gap) + turn)
        return whole[:, :LONG], whole[:, gap:]
    if task == "echo":
        x = rng.choice([-1.0, 1.0], (many, LONG))
        y = np.zeros_like(x)
        y[:, gap:] = x[:, :-gap]
        return x, y
    x = np.where(rng.random((many, LONG)) < 1 / gap, rng.choice([-1.0, 1.0], (many, LONG)), 0)
    y = np.zeros_like(x)
    for t in range(LONG):
        y[:, t] = np.where(x[:, t] != 0, x[:, t], y[:, t - 1] if t else 0)
    return x, y


def _table(a, b, rng):
    return Value(rng.normal(size=(a, b)) / np.sqrt(a))


class Plain:
    """One state, overwritten at every moment."""

    gates = 1

    def __init__(self, size, rng):
        self.size = size
        self.weights = [
            _table(1 + size, self.gates * size, rng),
            Value(np.zeros(self.gates * size)),
        ]
        self.out = [_table(size, 1, rng), Value(np.zeros(1))]

    def begin(self, many):
        return Value(np.zeros((many, self.size))), None

    def mix(self, x, state):
        table, shift = self.weights
        return joined([x, state]) @ table + shift

    def next(self, x, state, cell):
        return self.mix(x, state).tanh(), None

    def told(self, x, old, _cell, j, h, _new):
        """How neuron j got its state h from what came in and the old states."""
        table, shift = self.weights[:2]
        z = self.mix(Value(x), Value(old)).data[0, j]
        rows = [
            line(f"v_{i}*o_{i}", o * v, **{f"v_{i}": v, f"o_{i}": o})
            for i, (o, v) in enumerate(zip(old[0], table.data[1:, j], strict=True), 1)
        ]
        into = line("a*x", x[0, 0] * table.data[0, j], a=table.data[0, j], x=x[0, 0])
        rows = [into, *largest(rows, 6, old[0] @ table.data[1:, j]), line("b", shift.data[j])]
        return [
            equation("Weighted input", rows, total=("z", z)),
            equation("State", line("h = tanh(z)", h, z=z)),
        ]

    def read(self, x):
        """What comes out at every moment, and the states."""
        state, cell = self.begin(len(x))
        said, states, self.cells = [], [], []
        for t in range(x.shape[1]):
            state, cell = self.next(Value(x[:, t : t + 1]), state, cell)
            self.cells.append(None if cell is None else cell.data)
            said.append(state @ self.out[0] + self.out[1])
            states.append(state.data)
        return joined(said), np.stack(states, axis=1)


class Lstm(Plain):
    """A cell beside the state, with gates that let in, keep and let out."""

    gates = 4

    def __init__(self, size, rng):
        super().__init__(size, rng)
        self.weights[1].data[size : 2 * size] = 1.0  # at first it rather keeps what it has

    def begin(self, many):
        return Value(np.zeros((many, self.size))), Value(np.zeros((many, self.size)))

    def next(self, x, state, cell):
        n, mixed = self.size, self.mix(x, state)
        gates = mixed[:, : 3 * n].sigmoid()
        cell = gates[:, n : 2 * n] * cell + gates[:, :n] * mixed[:, 3 * n :].tanh()
        return gates[:, 2 * n :] * cell.tanh(), cell

    def told(self, x, old, cell, j, h, new):
        n, z = self.size, self.mix(Value(x), Value(old)).data[0]
        i, f, o = Value(z[[j, n + j, 2 * n + j]]).sigmoid().data
        g = np.tanh(z[3 * n + j])
        return [
            equation(
                "Gates: input, forget, output",
                line("i = sigmoid(z_i)", i, z_i=z[j]),
                line("f = sigmoid(z_f)", f, z_f=z[n + j]),
                line("o = sigmoid(z_o)", o, z_o=z[2 * n + j]),
            ),
            equation(
                "Cell and state",
                line("g = tanh(z_g)", g, z_g=z[3 * n + j]),
                line("c = f*c_old + i*g", new[0, j], f=f, c_old=cell[0, j], i=i, g=g),
                line("h = o*tanh(c)", h, o=o, c=new[0, j]),
            ),
        ]


class Gru(Plain):
    """One state, with a gate that mixes the old and the new."""

    gates = 2

    def __init__(self, size, rng):
        super().__init__(size, rng)
        self.fresh = [_table(1 + size, size, rng), Value(np.zeros(size))]
        self.weights += self.fresh

    def mix(self, x, state):
        return joined([x, state]) @ self.weights[0] + self.weights[1]

    def next(self, x, state, cell):
        n, gates = self.size, self.mix(x, state).sigmoid()
        renew, forget = gates[:, :n], gates[:, n:]
        fresh = (joined([x, forget * state]) @ self.fresh[0] + self.fresh[1]).tanh()
        return renew * fresh + (1 - renew) * state, None

    def told(self, x, old, _cell, j, h, _new):
        n, z = self.size, self.mix(Value(x), Value(old)).data[0]
        gates = Value(z).sigmoid().data
        inner = (
            joined([Value(x), Value(gates[None, n:] * old)]) @ self.fresh[0] + self.fresh[1]
        ).data[0, j]
        return [
            equation(
                "Update gate",
                line("u = sigmoid(z_u)", gates[j], z_u=z[j]),
                line("r = sigmoid(z_r)", gates[n + j], z_r=z[n + j]),
            ),
            equation(
                "State",
                line("g = tanh(z_g)", np.tanh(inner), z_g=inner),
                line("h = u*g + (1 - u)*h_old", h, u=gates[j], g=np.tanh(inner), h_old=old[0, j]),
            ),
        ]


def _told(net, x, said, states, wanted, error, count):
    """One moment of the signal that is shown: the output, and the state it hangs on most."""
    t, out, shift = SHOWN, net.out[0].data[:, 0], net.out[1].data[0]
    h = states[0, t]
    j = int(np.abs(h * out).argmax())
    pairs = largest(
        [
            line(f"w_{k}*h_{k}", a * b, **{f"w_{k}": a, f"h_{k}": b})
            for k, (a, b) in enumerate(zip(out, h, strict=True), 1)
        ],
        6,
        h @ out,
    )
    cells = net.cells[t - 1], net.cells[t]
    one = [None if c is None else c[:1] for c in cells]
    how = net.told(x[:1, t : t + 1], states[:1, t - 1], one[0], j, h[j], one[1])
    how[-1] = how[-1] | {"lead": f"{how[-1]['lead']}, neuron {j + 1}"}
    return [
        *how,
        equation(f"Output at moment {t + 1}", pairs, line("b_y", shift), total=("y", said[0, t])),
        equation("Test error", line("E = S/N", error, S=wanted, N=count)),
    ]


def _still(net):
    """The same network with the weights of now. Learning gives it new ones and leaves these alone."""
    kept = copy(net)
    kept.weights, kept.out = ([Value(w.data) for w in some] for some in (net.weights, net.out))
    if hasattr(net, "fresh"):
        kept.fresh = kept.weights[2:]
    return kept


def _at_moment(net, x, said, wanted, states, cells_, u, v):
    """The output at a moment, or the state of one neuron there if it is pointed at below."""
    t, size = int(np.clip(round(u), 0, LONG - 1)), states.shape[2]
    below = v < -1.95
    h, out, shift = states[0, t], net.out[0].data[:, 0], net.out[1].data[0]
    j = (
        int(np.clip((-1.95 - v) / 1.55 * size, 0, size - 1))
        if below
        else int(np.abs(h * out).argmax())
    )
    old = states[:1, t - 1] if t else np.zeros((1, size))
    was, now = (
        (None, None) if cells_ is None else (cells_[t - 1] if t else np.zeros((1, size)), cells_[t])
    )
    how = net.told(x[:1, t : t + 1], old, was, j, h[j], now)
    how[0] = how[0] | {"lead": f"Neuron {j + 1} at moment {t + 1}: {how[0]['lead'].lower()}"}
    rows = [
        line(f"w_{k}*h_{k}", a * b, **{f"w_{k}": a, f"h_{k}": b})
        for k, (a, b) in enumerate(zip(out, h, strict=True), 1)
    ]
    answer = [
        equation(f"Output at moment {t + 1}", rows, line("b_y", shift), total=("y", said[t])),
        equation(
            "Error at this moment",
            line("e = (y - target)^2", (said[t] - wanted[t]) ** 2, y=said[t], target=wanted[t]),
        ),
    ]
    high, row = 1.55 / size, -1.95 - (j + 0.5) * 1.55 / size
    box = [
        (t - 0.5, row - high / 2),
        (t + 0.5, row - high / 2),
        (t + 0.5, row + high / 2),
        (t - 0.5, row + high / 2),
        (t - 0.5, row - high / 2),
    ]
    layers = [
        lines([box], "ink", width=2),
        lines([[(t, 1.5), (t, -1.5)]], "soft", dash=True, width=1),
    ]
    layers.append(dots([(t, said[t])], "ink", size=1.3))
    what = f"Neuron {j + 1}, moment {t + 1}" if below else f"Moment {t + 1}"
    return Asked(
        what, (t, row if below else said[t]), [*how, *answer] if below else [*answer, *how], layers
    )


SHOWN = 25  # the moment whose numbers are shown


def _learn(kind):
    def run(s):
        rng = np.random.default_rng(s.data_seed)
        x, y = signals(s.task, s.gap, MANY, rng)
        new_x, new_y = signals(s.task, s.gap, 40, rng)
        net = kind(s.neurons, np.random.default_rng(s.seed))
        adam = Adam(net.weights + net.out, s.rate)
        begin = s.gap if s.task == "echo" else 0  # before that nobody can know the answer
        count, idle = sum(w.data.size for w in adam.weights), float((new_y[:, begin:] ** 2).mean())
        seen, time = shown(s.steps, 60), np.arange(LONG)
        given = [
            dots(np.column_stack([time, new_x[0]]), "soft", size=0.8),
            curve(time, new_y[0], 1, dash=True, width=2),
        ]
        names = words(
            [[LONG / 2, -1.75]],
            [f"hidden state of the {s.neurons} neurons over time"],
            color="soft",
        )
        for k in range(s.steps + 1):
            if k in seen:
                said, states = net.read(new_x)
                # Reading the training signals overwrites them.
                kept = None if net.cells[0] is None else [one[:1].copy() for one in net.cells]
                error = float(((said.data - new_y)[:, begin:] ** 2).mean())
                off = (said.data - new_y)[:, begin:]
                math = _told(net, new_x, said.data, states, (off**2).sum(), error, off.size)
                learned = float(((net.read(x)[0].data - y)[:, begin:] ** 2).mean())
                yield Frame(
                    k,
                    "Orange: target. Blue: output for a signal it has never seen. Dots: input.",
                    [
                        *given,
                        curve(time, said.data[0], 0, width=2.5),
                        names,
                        cells(states[0].T, [-0.5, -3.5, LONG - 0.5, -1.95], alpha=0.95),
                    ],
                    [
                        (number(error), "test error"),
                        (number(learned), "training error"),
                    ],
                    {
                        "error": {
                            "test": error,
                            "training": learned,
                            "always answering 0": idle,
                        }
                    },
                    {
                        "Weights": str(count),
                        "Required memory": f"{s.gap} time steps"
                        if s.task != "hold"
                        else f"about {s.gap} time steps",
                    },
                    BOX,
                    math,
                    partial(
                        _at_moment, _still(net), new_x, said.data[0].copy(), new_y[0], states[:1].copy(),
                        kept,
                    ),
                )  # fmt: skip
            if k < s.steps:
                missed = (net.read(x)[0] - y)[:, begin:]
                adam.step((missed * missed).mean(), longest=1.0)

    return run


OWN = (
    Dial("neurons", "Neurons", 12, 2, 24, whole=True),
    Dial("rate", "Learning rate", 0.02, 0.001, 0.1, fine=True, most=3),
    Dial("steps", "Steps", 200, 10, 400, whole=True),
    Dial("seed", "Seed of the weights", 0, 0, 99, whole=True),
)

MEMORY = Lab(
    "Recurrent networks (RNN, LSTM, GRU)",
    "The input arrives one time step at a time, and the answer depends on earlier inputs. Three recurrent cells are trained on the same task.",
    {
        "lstm": Method(
            "LSTM",
            "A cell state next to the hidden state. Input, forget and output gates control it, so values can be kept for a long time.",
            _learn(Lstm),
            OWN,
            asks="a moment, or a neuron below: how the state and the output are made",
        ),
        "gru": Method(
            "GRU",
            "One gate blends the old state with the new one, another one resets it. Fewer weights than an LSTM.",
            _learn(Gru),
            OWN,
            asks="a moment, or a neuron below: how the state and the output are made",
        ),
        "rnn": Method(
            "Plain RNN",
            "The whole state is overwritten at every time step. Old information fades, and so do the gradients during training.",
            _learn(Plain),
            OWN,
            asks="a moment, or a neuron below: how the state and the output are made",
        ),
    },
    (
        Choice(
            "task",
            "Task",
            {
                "hold": "Hold the last pulse",
                "echo": "Repeat with a delay",
                "wave": "Continue a sine wave",
            },
        ),
        Dial("gap", "Time steps to remember", 6, 1, 20, whole=True),
        Dial("data_seed", "Seed of the signals", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "LSTM holds a value",
            "A pulse arrives about every 20 time steps and sets the target until the next one. The stripes below show neurons that keep their value in between.",
            "lstm",
            {"gap": 20},
        ),
        Example(
            "The same task, plain RNN",
            "Without gates the state is overwritten at each step. The network learns the task too, but its output drifts and its error stays several times larger.",
            "rnn",
            {"gap": 20},
        ),
        Example(
            "Continuing a sine wave",
            "Every wave has a different frequency. After the first few time steps the network has identified it and the output fits.",
            "gru",
            {"task": "wave", "gap": 3},
        ),
        Example(
            "Overfitting on the delay task",
            "The target is the input from 18 steps earlier. The training error falls, but the test error is no better than always answering 0.",
            "lstm",
            {"task": "echo", "gap": 18, "steps": 400},
        ),
        Example(
            "Learning rate fifty times larger",
            "The training error ends above that of always answering 0. An LSTM learns the same task even with this rate.",
            "rnn",
            {"rate": 1},
        ),
    ),
    equal=False,
)
