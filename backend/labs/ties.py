"""Things that are tied to each other: what a net of ties tells about them."""

import numpy as np

from labs.lab import Dial, Example, Frame, Lab, Method, dots, lines, number, percent, shown, words
from labs.slopes import Adam, Value

BOX = (-1.12, -1.12, 1.12, 1.12)


class Net:
    """People in circles of friends. Friends are often of the same circle."""

    def __init__(self, s):
        rng = np.random.default_rng(s.data_seed)
        n, k = s.people, s.circles
        self.circle = np.sort(np.arange(n) % k)
        same = self.circle[:, None] == self.circle
        size = max(n / k, 1)
        chance = np.where(
            same,
            min(s.friends * (1 - s.mixed) / size, 1),
            min(s.friends * s.mixed / max(n - size, 1), 1),
        )
        ties = np.triu(rng.random((n, n)) < chance, 1)
        # Nobody is alone: everyone without a tie gets one in the own circle.
        for i in np.flatnonzero(~(ties | ties.T).any(axis=1)):
            j = rng.choice(np.flatnonzero(same[i] & (np.arange(n) != i)))
            ties[min(i, j), max(i, j)] = True
        self.ties = (ties | ties.T) * 1.0
        self.told = np.zeros(n, dtype=bool)
        for c in range(k):
            own = np.flatnonzero(self.circle == c)
            self.told[rng.choice(own, min(s.told, len(own)), replace=False)] = True
        self.places = self._lay_out(rng)
        a, b = np.nonzero(np.triu(self.ties))
        self.lines = lines(
            np.stack([self.places[a], self.places[b]], axis=1), "soft", alpha=0.3, width=1
        )

    def _lay_out(self, rng):
        """Ties are springs, and all push each other away (Fruchterman and Reingold)."""
        n = len(self.ties)
        x, ideal = rng.uniform(-1, 1, (n, 2)), 1.6 / np.sqrt(n)
        for step in range(200):
            gap = x[:, None] - x[None]
            far = np.sqrt((gap**2).sum(axis=2)) + 1e-9
            force = ideal**2 / far**2 - self.ties * far / ideal
            np.fill_diagonal(force, 0)
            move = (gap * force[..., None]).sum(axis=1) - 0.15 * x
            length = np.sqrt((move**2).sum(axis=1, keepdims=True)) + 1e-9
            x = x + move / length * np.minimum(length, 0.15 * (1 - step / 200))
        x = x - (x.max(axis=0) + x.min(axis=0)) / 2
        return x / np.abs(x).max()

    def smooth(self):
        """Everyone takes the average of the friends and oneself, weighed by how many they have."""
        ties = self.ties + np.eye(len(self.ties))
        share = 1 / np.sqrt(ties.sum(axis=1))
        return ties * share[:, None] * share


def _answer(net, step, say, chances, marks, facts):
    guess, sure = chances.argmax(axis=1), chances.max(axis=1)
    rest = ~net.told
    good = float((guess == net.circle)[rest].mean()) if rest.any() else 1.0
    wrong = rest & (guess != net.circle)
    layers = [
        net.lines,
        dots(net.places, guess, alpha=0.25 + 0.75 * sure, size=1.5),
        dots(net.places[net.told], "ink", ring=True, size=1.2),
    ]
    layers.append(words(net.places[wrong], ["×"] * int(wrong.sum()), size=15))
    known = float((guess == net.circle)[net.told].mean())
    return Frame(
        step,
        say,
        layers,
        [
            (percent(good), "of the others are right"),
            (percent(known), "of the known ones are right"),
        ],
        {"right in %": {"others": 100 * good, "known ones": 100 * known}, **marks},
        {
            "Known": f"{net.told.sum()} of {len(net.ties)}",
            "Ties": str(int(net.ties.sum() / 2)),
            **facts,
        },
        BOX,
    )


def convolution(s):
    """A graph network: what a person is comes from the friends, twice over."""
    net, rng = Net(s), np.random.default_rng(s.seed)
    n, k, smooth = len(net.ties), s.circles, Value(net.smooth())
    first, second = (
        Value(rng.normal(size=(n, s.neurons)) / np.sqrt(s.neurons)),
        Value(rng.normal(size=(s.neurons, k)) / np.sqrt(s.neurons)),
    )
    adam, seen = Adam([first, second], s.rate), shown(s.steps, 60)
    rows = np.flatnonzero(net.told)
    for step in range(s.steps + 1):
        # Nobody has any property but a name, so the first table has a row for everyone.
        chances = (smooth @ ((smooth @ first).tanh() @ second)).log_chances()
        loss = -chances[rows, net.circle[rows]].mean()
        if step in seen:
            yield _answer(
                net,
                step,
                "It only learns from the ringed ones. The others get their colour through their ties. A cross means: wrong.",
                np.exp(chances.data),
                {"loss": float(loss.data)},
                {"Weights": str(first.data.size + second.data.size)},
            )
        if step < s.steps:
            adam.step(loss + ((first * first).sum() + (second * second).sum()) * s.price)


def spreading(s):
    """Label spreading: the known colours flow along the ties until nothing changes."""
    net = Net(s)
    ties = net.ties / np.sqrt(np.outer(net.ties.sum(axis=1), net.ties.sum(axis=1)))
    known = np.where(net.told[:, None], np.eye(s.circles)[net.circle], 0)
    flow = known.copy()
    for step in range(101):
        whole = flow.sum(axis=1, keepdims=True)
        chances = np.where(whole > 0, flow / np.maximum(whole, 1e-300), 1 / s.circles)
        new = s.far * ties @ flow + (1 - s.far) * known
        moved = float(np.abs(new - flow).max())
        done = moved < 1e-4 or step == 100
        yield _answer(
            net,
            step,
            "Nothing changes any more."
            if done
            else "Everyone takes over some colour from the friends. The ringed ones keep giving theirs.",
            chances,
            {"largest change": moved},
            {},
        )
        if done:
            return
        flow = new


def importance(s):
    """PageRank: where somebody is found who follows ties by chance, for ever."""
    net = Net(s)
    n, step_to = len(net.ties), net.ties / net.ties.sum(axis=1, keepdims=True)
    rank = np.zeros(n)
    rank[0] = 1.0
    friends = net.ties.sum(axis=1)
    for step in range(201):
        new = s.follow * rank @ step_to + (1 - s.follow) / n
        moved = float(np.abs(new - rank).sum())
        done = moved < 1e-6 or step == 200
        top = np.argsort(-rank, kind="stable")[:3]
        alike = float(np.corrcoef(rank, friends)[0, 1]) if friends.std() > 0 else 1.0
        if done or step in shown(200, 60):
            yield Frame(
                step,
                "It has settled: the walker's chance to be at each place stays the same."
                if done
                else "A walker begins at one place and follows a tie by chance each time. The size is the chance that it is there.",
                [
                    net.lines,
                    dots(net.places, 0, size=np.clip(np.sqrt(rank * n) * 1.5, 0.25, 6)),
                    words(net.places[top], ["1", "2", "3"]),
                ],
                [
                    (percent(float(rank[top[0]])), "of the time at the first place"),
                    (number(alike), "agrees with the number of ties"),
                ],
                {"change in a step": moved},
                {
                    "First": f"{int(friends[top[0]])} ties",
                    "Second": f"{int(friends[top[1]])} ties",
                    "Third": f"{int(friends[top[2]])} ties",
                },
                BOX,
            )
        if done:
            return
        rank = new


TIES = Lab(
    "Known by their friends",
    "People and who knows whom. A few of them, ringed, tell which circle they belong to. The ties tell the rest.",
    {
        "convolution": Method(
            "Graph network (GCN)",
            "Two layers. In each of them everyone mixes the numbers of the friends with the own ones. It learns from the few that are known.",
            convolution,
            (
                Dial("neurons", "Neurons", 8, 2, 32, whole=True),
                Dial("rate", "Learning rate", 0.03, 0.001, 0.3, fine=True),
                Dial("price", "Price of large weights", 0.0005, 0, 0.05, fine=True),
                Dial("steps", "Steps", 150, 10, 400, whole=True),
                Dial("seed", "Seed of the weights", 0, 0, 99, whole=True),
            ),
        ),
        "spreading": Method(
            "Label spreading",
            "No weights at all: the known colours flow along the ties, again and again, and grow weaker on the way.",
            spreading,
            (Dial("far", "How far they flow", 0.9, 0.05, 0.99),),
        ),
        "importance": Method(
            "PageRank",
            "Asks something else: who is important? One is, if important ones are tied to one.",
            importance,
            (Dial("follow", "Share of steps along a tie", 0.85, 0, 0.99),),
        ),
    },
    (
        Dial("people", "People", 80, 12, 150, whole=True),
        Dial("circles", "Circles", 3, 2, 6, whole=True),
        Dial("friends", "Friends of each", 6, 2, 15),
        Dial("mixed", "Share of friends in other circles", 0.15, 0, 0.8),
        Dial("told", "Known in each circle", 2, 1, 10, whole=True),
        Dial("data_seed", "Seed of the net", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "Six are enough",
            "Only two of each circle are known. The ties carry it to everyone else.",
            "convolution",
        ),
        Example(
            "The same without a network",
            "Colours only flow. It has nothing to learn, and on a net like this it does no worse.",
            "spreading",
        ),
        Example(
            "Friends everywhere",
            "When most friends are from other circles, the ties tell nothing any more, and it can only guess.",
            "convolution",
            {"mixed": 0.65},
        ),
        Example(
            "Who is in the middle?",
            "Many ties help, but ties to those with many ties help more.",
            "importance",
        ),
    ),
    rules=False,
)
