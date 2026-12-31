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
            (percent(good), "test accuracy"),
            (percent(known), "training accuracy"),
        ],
        {"accuracy, in %": {"others": 100 * good, "labelled nodes": 100 * known}, **marks},
        {
            "Labelled": f"{net.told.sum()} of {len(net.ties)}",
            "Edges": str(int(net.ties.sum() / 2)),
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
                "Only the ringed nodes have a label. The others are classified through their edges. A cross marks a wrong prediction.",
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
            "Converged."
            if done
            else "Every node takes the mean of its neighbours’ labels. The ringed nodes keep their own.",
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
                "Converged: the probability of each node no longer changes."
                if done
                else "A random walker follows edges and sometimes jumps to a random node. The size of a node is the probability of finding the walker there.",
                [
                    net.lines,
                    dots(net.places, 0, size=np.clip(np.sqrt(rank * n) * 1.5, 0.25, 6)),
                    words(net.places[top], ["1", "2", "3"]),
                ],
                [
                    (percent(float(rank[top[0]])), "probability of the top node"),
                    (number(alike), "correlation with the degree"),
                ],
                {"change per step": moved},
                {
                    "First": f"{int(friends[top[0]])} edges",
                    "Second": f"{int(friends[top[1]])} edges",
                    "Third": f"{int(friends[top[2]])} edges",
                },
                BOX,
            )
        if done:
            return
        rank = new


TIES = Lab(
    "Learning on graphs",
    "A social network with several communities. Only the ringed nodes have a label. The edges are used to classify the others.",
    {
        "convolution": Method(
            "Graph convolutional network (GCN)",
            "Two layers. In each one, every node mixes its features with those of its neighbours. Trained on the few labelled nodes.",
            convolution,
            (
                Dial("neurons", "Neurons", 8, 2, 32, whole=True),
                Dial("rate", "Learning rate", 0.03, 0.001, 0.3, fine=True),
                Dial("price", "Weight decay", 0.0005, 0, 0.05, fine=True),
                Dial("steps", "Steps", 150, 10, 400, whole=True),
                Dial("seed", "Seed of the weights", 0, 0, 99, whole=True),
            ),
        ),
        "spreading": Method(
            "Label spreading",
            "No trained weights. The known labels are passed along the edges repeatedly and get weaker with distance.",
            spreading,
            (Dial("far", "Spreading factor α", 0.9, 0.05, 0.99),),
        ),
        "importance": Method(
            "PageRank",
            "A different question: which nodes are important? A node is important if important nodes link to it.",
            importance,
            (Dial("follow", "Damping factor", 0.85, 0, 0.99),),
        ),
    },
    (
        Dial("people", "Nodes", 80, 12, 150, whole=True),
        Dial("circles", "Communities", 3, 2, 6, whole=True),
        Dial("friends", "Mean degree", 6, 2, 15),
        Dial("mixed", "Share of edges between communities", 0.15, 0, 0.8),
        Dial("told", "Labelled nodes per community", 2, 1, 10, whole=True),
        Dial("data_seed", "Seed of the graph", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "GCN with six labels",
            "Two labelled nodes per community. The edges are enough to classify the rest.",
            "convolution",
        ),
        Example(
            "The same graph, label spreading",
            "No training at all, and on a graph like this it is just as accurate.",
            "spreading",
        ),
        Example(
            "No community structure",
            "If most edges lead to other communities, they carry no information about the label, and the prediction is a guess.",
            "convolution",
            {"mixed": 0.65},
        ),
        Example(
            "PageRank",
            "Many edges help. Edges to nodes that have many edges themselves help more.",
            "importance",
        ),
    ),
    rules=False,
)
