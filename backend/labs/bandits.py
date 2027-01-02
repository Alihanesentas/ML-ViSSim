"""Machines that pay by chance: find the best one while playing."""

import numpy as np

from core.told import equation, line, note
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
        # Of the first player, for the equations: the last round, and why this arm was chosen.
        self.last, self.scores, self.learned = None, None, None

    def told(self, lost, before):
        """The equations of the last round of the first player."""
        if self.last is None:
            return []
        arm, old, won = self.last
        math = [self.scores()] if self.scores else []
        math.append(
            equation(
                f"Mean reward of arm {arm + 1}",
                line(
                    "Q = Q_old + (r - Q_old)/n",
                    self.mean[0, arm],
                    Q_old=old,
                    r=won,
                    n=self.count[0, arm],
                ),
            )
        )
        if self.learned:
            math.append(self.learned())
        math.append(
            equation(
                "Regret",
                line(
                    "R = R_old + μ_best - μ_a",
                    lost,
                    R_old=before,
                    μ_best=self.pays.max(),
                    μ_a=self.pays[arm],
                ),
            )
        )
        return math

    def play(self, which):
        rows = np.arange(GAMES)
        won = self.pays[which] + self.noise * self.rng.normal(size=GAMES)
        self.count[rows, which] += 1
        old = self.mean[0, which[0]]
        self.mean[rows, which] += (won - self.mean[rows, which]) / self.count[rows, which]
        self.last = which[0], old, won[0]
        return won


def _run(s, choose, learn=None, belief=None):
    """Plays. `choose` gives the machine of every player, `belief` low and high for the first one."""
    table, last = _Table(s), 0
    best, lost, right, before = table.pays.max(), np.zeros(GAMES), 0, 0.0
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
        [[i, -top * 1.18] for i in places], [f"arm {i + 1}" for i in places], color="soft"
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
                f"Arm {last + 1} was played. The dashed lines are the true mean rewards."
                if t
                else "The dashed lines are the true mean rewards, unknown to the player.",
                layers,
                [
                    (number(float(lost.mean())), f"regret, mean of {GAMES} runs"),
                    (percent(right), "play the best arm now"),
                ],
                {
                    "regret": float(lost.mean()),
                    "runs playing the best arm, in %": 100 * right,
                },
                {
                    "Best arm": str(int(table.pays.argmax()) + 1),
                    "Regret of this run": number(float(lost[0])),
                },
                box,
                table.told(lost[0], before),
            )
        if t == s.rounds:
            return
        which = choose(table, t)
        won = table.play(which)
        if learn is not None:
            learn(table, which, won, t)
        before = lost[0]
        lost += best - table.pays[which]
        right, last = float((which == table.pays.argmax()).mean()), int(which[0])


def _highest(values, rng):
    """The best of every row. Equal ones are drawn by lot."""
    return np.where(
        values == values.max(axis=1, keepdims=True), rng.random(values.shape), -1
    ).argmax(axis=1)


def _choice(lead, rows, best):
    """What the first player has looked at before the last round. Made only if it is shown."""
    return lambda: equation(lead, rows or [note("rounds played", 0)], best=best)


def greedy(s):
    def choose(table, t):
        known = np.where(table.count > 0, table.mean, np.inf if s.hopeful > 0 else 0)
        which, by_chance = _highest(known, table.rng), table.rng.random(GAMES) < s.curious
        table.scores = _choice(
            "Random arm (ε)" if by_chance[0] else "Greedy choice, highest Q",
            [line(f"Q_{i + 1}", q) for i, q in enumerate(table.mean[0]) if table.count[0, i]],
            None if by_chance[0] or np.isinf(known[0]).any() else "max",
        )
        return np.where(by_chance, table.rng.integers(0, s.machines, GAMES), which)

    yield from _run(s, choose)


def bounds(s):
    def wide(table, t):
        bonus = s.bold * table.noise * np.sqrt(2 * np.log(t + 2) / np.maximum(table.count, 1))
        return np.where(table.count > 0, bonus, 1e9)  # what was never tried comes first

    def choose(table, t):
        bonus = wide(table, t)
        count, mean, c = table.count[0].copy(), table.mean[0].copy(), s.bold * table.noise
        table.scores = _choice(
            "Upper confidence bound",
            [
                line(f"Q_{i + 1} + c*sqrt(2*log(t)/n_{i + 1})", mean[i] + bonus[0, i],
                     **{f"Q_{i + 1}": mean[i], f"n_{i + 1}": count[i]}, c=c, t=t + 2)
                for i in range(s.machines)
                if count[i]
            ],
            "max" if count.all() else None,
        )  # fmt: skip
        return _highest(table.mean + bonus, table.rng)

    yield from _run(
        s,
        choose,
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
        push = table.rng.normal(size=middle.shape)
        drawn = middle + wide * push
        table.scores = _choice(
            "Sample from each posterior",
            [
                line(f"μ_{i + 1} + σ_{i + 1}*z_{i + 1}", drawn[0, i],
                     **{f"μ_{i + 1}": middle[0, i], f"σ_{i + 1}": wide[0, i], f"z_{i + 1}": push[0, i]})
                for i in range(s.machines)
            ],
            "max",
        )  # fmt: skip
        return drawn.argmax(axis=1)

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
        old, base, arm = likes[0].copy(), average[0], which[0]
        likes[:] += s.rate * better * ((np.arange(s.machines) == which[:, None]) - p)
        new = likes[0].copy()
        table.scores = _choice(
            "Softmax policy",
            [
                line(f"exp(H_{i + 1})/Z", p[0, i], **{f"H_{i + 1}": old[i] - old.max()},
                     Z=np.exp(old - old.max()).sum())
                for i in range(s.machines)
            ],
            int(arm),
        )  # fmt: skip
        table.learned = lambda: equation(
            f"Preference of arm {arm + 1}",
            line(
                "H = H_a + α*(r - b)*(1 - π_a)",
                new[arm],
                H_a=old[arm],
                α=s.rate,
                r=won[0],
                b=base,
                π_a=p[0, arm],
            ),
        )
        average[:] += (won - average) / (t + 1)

    yield from _run(s, choose, learn)


BANDITS = Lab(
    "Multi-armed bandits",
    "Each arm pays a random reward with a fixed but unknown mean. Playing an arm gives information about it, but costs reward if it is not the best one: exploration against exploitation.",
    {
        "thompson": Method(
            "Thompson sampling",
            "Keeps a posterior for the mean of every arm, draws one sample from each and plays the highest. Uncertain arms get explored automatically.",
            thompson,
            (Dial("prior", "Width of the prior", 1, 0.1, 5, fine=True, least=0.001, most=100),),
        ),
        "bounds": Method(
            "Upper confidence bound (UCB)",
            "Plays the arm with the highest upper bound: its mean so far plus a bonus that shrinks with every play.",
            bounds,
            (Dial("bold", "Size of the bonus", 1, 0, 3, most=50),),
        ),
        "greedy": Method(
            "Epsilon-greedy",
            "Plays the arm with the best mean so far, and a random arm with probability ε. The exploration never stops.",
            greedy,
            (
                Dial("curious", "Exploration rate ε", 0.1, 0, 1),
                Dial("hopeful", "Play every arm once first (1) or not (0)", 0, 0, 1, whole=True),
            ),
        ),
        "gradient": Method(
            "Gradient bandit",
            "Learns a preference for every arm instead of a mean. Rewards above the average increase the preference. This is the simplest policy gradient method.",
            gradient,
            (Dial("rate", "Learning rate", 0.2, 0.01, 2, fine=True, most=100),),
        ),
    },
    (
        Dial("machines", "Arms", 6, 2, 10, whole=True),
        Dial("unlike", "Spread of the true means", 1, 0.1, 2),
        Dial("noise", "Reward noise", 1, 0, 3, most=20),
        Dial("rounds", "Plays", 500, 10, 2000, whole=True),
        Dial("data_seed", "Seed of the arms", 0, 0, 99, whole=True),
        Dial("seed", "Seed of the rewards", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "Posteriors that narrow",
            "The bars are the posteriors. Bad arms keep a wide one, because they are not worth more plays.",
            "thompson",
        ),
        Example(
            "No exploration",
            "With ε = 0 many runs stay with the first arm that paid well, and the regret grows linearly.",
            "greedy",
            {"curious": 0},
        ),
        Example(
            "Constant exploration",
            "With ε = 0.1 almost every run finds the best arm, but keeps paying for exploration it no longer needs.",
            "greedy",
            {"rounds": 2000},
        ),
        Example(
            "Learning rate too high",
            "A few early rewards decide, and the softmax policy hardly tries another arm afterwards. At the end less than a third of the runs play the best arm, with the usual rate more than three quarters.",
            "gradient",
            {"rate": 20},
        ),
    ),
    equal=False,
    rules=False,
)
