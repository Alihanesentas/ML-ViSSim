"""Machines that pay by chance: find the best one while playing."""

import numpy as np

from labs.lab import Dial, Example, Frame, Lab, Method, dots, lines, number, percent, shown, words

GAMES = 200  # other players with the same rule, for a fair average


def _pays(s) -> np.ndarray:
    return np.random.default_rng(s.data_seed).uniform(-1, 1, s.machines) * s.unlike


class _Table:
    """What many players know: one row for each of them."""

    def __init__(self, s):
        self.pays, self.noise = _pays(s), max(s.noise, 1e-6)
        self.rng = np.random.default_rng(s.seed)
        shape = (GAMES, s.machines)
        self.count, self.mean = np.zeros(shape), np.zeros(shape)

    def play(self, which):
        rows = np.arange(GAMES)
        won = self.pays[which] + self.noise * self.rng.normal(size=GAMES)
        self.count[rows, which] += 1
        self.mean[rows, which] += (won - self.mean[rows, which]) / self.count[rows, which]
        return won


def _run(s, choose, learn=None, belief=None):
    """Plays. `choose` gives the machine of every player, `belief` low and high for the first one."""
    table, last = _Table(s), 0
    best, lost, right = table.pays.max(), np.zeros(GAMES), 0
    seen, places = shown(s.rounds, 80), np.arange(s.machines)
    top = float(np.abs(table.pays).max() + 2 * s.noise + 0.2)
    box = (-0.6, -top * 1.25, s.machines - 0.4, top)
    truth = lines(
        [[[i - 0.32, v], [i + 0.32, v]] for i, v in enumerate(table.pays)],
        "soft",
        dash=True,
        width=2,
    )
    names = words(
        [[i, -top * 1.18] for i in places], [f"machine {i + 1}" for i in places], color="soft"
    )
    for t in range(s.rounds + 1):
        if t in seen:
            count, mean = table.count[0], table.mean[0]
            tried = count > 0
            layers = [truth, names]
            if belief is not None and tried.any():
                low, high = belief(table, t)
                ends = np.clip(np.stack([low, high]), -top, top)
                layers.append(
                    lines(
                        [[[i, ends[0, i]], [i, ends[1, i]]] for i in places[tried]],
                        0,
                        alpha=0.5,
                        width=9,
                    )
                )
            layers.append(dots(np.column_stack([places, mean])[tried], 0, size=1.5))
            if t:
                layers.append(dots([[last, mean[last]]], 1, ring=True, size=1.5))
            layers.append(words([[i, -top * 1.05] for i in places], [f"{int(c)} ×" for c in count]))
            yield Frame(
                t,
                f"Now machine {last + 1} was chosen. The dashed lines are what each really pays on average."
                if t
                else "Nobody knows which machine pays best: the dashed lines are hidden from the player.",
                layers,
                [
                    (number(float(lost.mean())), f"lost by not knowing, mean of {GAMES}"),
                    (percent(right), "choose the best one now"),
                ],
                {
                    "lost by not knowing": float(lost.mean()),
                    "players at the best one in %": 100 * right,
                },
                {
                    "Best machine": str(int(table.pays.argmax()) + 1),
                    "Lost by this player": number(float(lost[0])),
                },
                box,
            )
        if t == s.rounds:
            return
        which = choose(table, t)
        won = table.play(which)
        if learn is not None:
            learn(table, which, won, t)
        lost += best - table.pays[which]
        right, last = float((which == table.pays.argmax()).mean()), int(which[0])


def _highest(values, rng):
    """The best of every row. Equal ones are drawn by lot."""
    return np.where(
        values == values.max(axis=1, keepdims=True), rng.random(values.shape), -1
    ).argmax(axis=1)


def greedy(s):
    def choose(table, t):
        known = np.where(table.count > 0, table.mean, np.inf if s.hopeful > 0 else 0)
        which, by_chance = _highest(known, table.rng), table.rng.random(GAMES) < s.curious
        return np.where(by_chance, table.rng.integers(0, s.machines, GAMES), which)

    yield from _run(s, choose)


def bounds(s):
    def wide(table, t):
        bonus = s.bold * table.noise * np.sqrt(2 * np.log(t + 2) / np.maximum(table.count, 1))
        return np.where(table.count > 0, bonus, 1e9)  # what was never tried comes first

    yield from _run(
        s,
        lambda table, t: _highest(table.mean + wide(table, t), table.rng),
        belief=lambda table, t: (
            table.mean[0] - wide(table, t)[0],
            table.mean[0] + wide(table, t)[0],
        ),
    )


def thompson(s):
    """Draws a value from its belief about every machine and takes the highest."""

    def belief(table):
        sure = 1 / s.prior**2 + table.count / table.noise**2
        return table.mean * table.count / table.noise**2 / sure, 1 / np.sqrt(sure)

    def choose(table, t):
        middle, wide = belief(table)
        return (middle + wide * table.rng.normal(size=middle.shape)).argmax(axis=1)

    def ends(table, t):
        middle, wide = belief(table)
        return middle[0] - 2 * wide[0], middle[0] + 2 * wide[0]

    yield from _run(s, choose, belief=ends)


def gradient(s):
    """The smallest policy gradient: likes for every machine, no belief about what they pay."""
    likes, average = np.zeros((GAMES, s.machines)), np.zeros(GAMES)

    def chances():
        z = np.exp(likes - likes.max(axis=1, keepdims=True))
        return z / z.sum(axis=1, keepdims=True)

    def choose(table, t):
        drawn = table.rng.random((GAMES, 1))
        return np.minimum((chances().cumsum(axis=1) < drawn).sum(axis=1), s.machines - 1)

    def learn(table, which, won, t):
        p = chances()
        better = (won - average)[:, None]
        likes[:] += s.rate * better * ((np.arange(s.machines) == which[:, None]) - p)
        average[:] += (won - average) / (t + 1)

    yield from _run(s, choose, learn)


BANDITS = Lab(
    "Try or stay",
    "Some machines pay by chance, each with an average of its own. Every try tells more about one of them and costs a try at the best one.",
    {
        "thompson": Method(
            "Thompson sampling",
            "Has a belief about every machine and draws one value from each. The highest is played, so doubt leads to trying.",
            thompson,
            (Dial("prior", "Width of the first belief", 1, 0.1, 5, fine=True),),
        ),
        "bounds": Method(
            "Upper bounds (UCB)",
            "Plays the machine that could be best at most: its average and a bonus that shrinks with every try.",
            bounds,
            (Dial("bold", "Size of the bonus", 1, 0, 3),),
        ),
        "greedy": Method(
            "Epsilon-greedy",
            "Plays what has paid best so far, and now and then any machine by chance, for ever.",
            greedy,
            (
                Dial("curious", "Share of tries by chance (epsilon)", 0.1, 0, 1),
                Dial("hopeful", "Try every machine first (1) or not (0)", 0, 0, 1, whole=True),
            ),
        ),
        "gradient": Method(
            "Gradient bandit",
            "Knows no averages, only how much it likes each machine. A win above the usual makes it like the machine more. This is the smallest policy gradient.",
            gradient,
            (Dial("rate", "Learning rate", 0.2, 0.01, 2, fine=True),),
        ),
    },
    (
        Dial("machines", "Machines", 6, 2, 10, whole=True),
        Dial("unlike", "How much they differ", 1, 0.1, 2),
        Dial("noise", "Chance in every win", 1, 0, 3),
        Dial("rounds", "Tries", 500, 10, 2000, whole=True),
        Dial("data_seed", "Seed of the machines", 0, 0, 99, whole=True),
        Dial("seed", "Seed of the chance", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "Doubt that shrinks",
            "The bars are what it believes. Bad machines keep a wide bar, for they are not worth another try.",
            "thompson",
        ),
        Example(
            "Never curious",
            "Without any tries by chance many players stay with the first machine that paid, and lose the same again and again.",
            "greedy",
            {"curious": 0},
        ),
        Example(
            "Curious for ever",
            "With a tenth of the tries by chance almost all find the best machine, but they go on paying for tries they no longer need.",
            "greedy",
            {"rounds": 2000},
        ),
    ),
    equal=False,
    rules=False,
)
