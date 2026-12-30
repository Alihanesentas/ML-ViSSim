"""Networks that read a signal step by step and have to remember."""

import numpy as np

from labs.lab import (
    Choice,
    Dial,
    Example,
    Frame,
    Lab,
    Method,
    cells,
    curve,
    dots,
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

    def read(self, x):
        """What comes out at every moment, and the states."""
        state, cell = self.begin(len(x))
        said, states = [], []
        for t in range(x.shape[1]):
            state, cell = self.next(Value(x[:, t : t + 1]), state, cell)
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
                error = float(((said.data - new_y)[:, begin:] ** 2).mean())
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
                )
            if k < s.steps:
                missed = (net.read(x)[0] - y)[:, begin:]
                adam.step((missed * missed).mean(), longest=1.0)

    return run


OWN = (
    Dial("neurons", "Neurons", 12, 2, 24, whole=True),
    Dial("rate", "Learning rate", 0.02, 0.001, 0.1, fine=True),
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
        ),
        "gru": Method(
            "GRU",
            "One gate blends the old state with the new one, another one resets it. Fewer weights than an LSTM.",
            _learn(Gru),
            OWN,
        ),
        "rnn": Method(
            "Plain RNN",
            "The whole state is overwritten at every time step. Old information fades, and so do the gradients during training.",
            _learn(Plain),
            OWN,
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
    ),
    equal=False,
)
