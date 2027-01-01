"""Things that are tied to each other: what a net of ties tells about them."""

from functools import partial

import numpy as np

from core.losses import cross_entropy, softmax
from core.told import equation, line, note, terms
from labs.lab import (
    Asked,
    Dial,
    Example,
    Frame,
    Lab,
    Method,
    dots,
    lines,
    nearest,
    number,
    percent,
    shown,
    words,
)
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


def _node(net, i, math):
    """A node that was asked for, with its edges."""
    friends = np.flatnonzero(net.ties[i])
    ways = lines([[net.places[i], net.places[j]] for j in friends], 0, width=2, alpha=0.9)
    mark = dots([net.places[i]], "ink", ring=True, size=2)
    return Asked(f"Node {i + 1}", tuple(net.places[i]), math, [ways, mark])


def _mixed_at(net, smooth, first, second, raw, u, v):
    """All scores of one node: from its neighbours, and those from their neighbours."""
    i = nearest(net.places, u, v)
    inner = np.tanh(smooth @ first)
    sent, top = inner @ second, int(raw[i].argmax())

    def neuron(j, h):
        near = np.flatnonzero(smooth[j])
        z = float(smooth[j] @ first[:, h])
        pairs = [(m + 1, smooth[j, m], first[m, h]) for m in near]
        name = f"z_{j + 1}_{h + 1}"
        return [
            terms(
                f"Neuron {h + 1} of node {j + 1}, over this node and its neighbours",
                f"s_{j + 1}_{{}}*e_{{}}_{h + 1}", pairs, (name, z),
            ),
            equation("", line(f"h_{h + 1} = tanh({name})", inner[j, h], **{name: z})),
        ]  # fmt: skip

    def signal(j, k):
        return [
            terms(
                f"What node {j + 1} sends for class {k}, over its neurons",
                f"h_{{}}*w_{{}}_{k}",
                ((h + 1, inner[j, h], second[h, k]) for h in range(len(second))),
                (f"u_{j + 1}", sent[j, k]),
                below=(lambda h: neuron(j, h - 1)) if k == top else None,
            )
        ]

    math = []
    for k in sorted(range(raw.shape[1]), key=lambda k: k != top):
        pairs = [(j + 1, smooth[i, j], sent[j, k]) for j in np.flatnonzero(smooth[i])]
        lead = f"Score of node {i + 1} for class {k}, over itself and its neighbours"
        sums = terms(
            lead, "s_{}*u_{}", pairs, (f"z_{k}", raw[i, k]), below=lambda j, k=k: signal(j - 1, k)
        )
        math.append({**sums, "rows": [_renamed(row, k) for row in sums["rows"]]})
    math += softmax(raw[i], top, f"Softmax for node {i + 1}")
    return _node(net, i, math)


def _renamed(row, k):
    """What a node sends differs from class to class, so the letter gets the class as well."""
    turn = lambda name: f"{name}_{k}" if name.startswith("u_") else name  # noqa: E731
    given = {turn(name): number for name, number in row["given"].items()}
    below = [
        {**one, "total": {**one["total"], "text": turn(one["total"]["text"])}}
        if one["total"]
        else one
        for one in row.get("below", [])
    ]
    text = "*".join(turn(part) for part in row["text"].split("*"))
    return {**row, "text": text, "given": given, **({"below": below} if below else {})}


def _spread_at(net, ties, before, known, flow, far, u, v):
    """All classes of one node: a share of its neighbours, and its own label."""
    i, math = nearest(net.places, u, v), []
    for k in range(flow.shape[1]):
        rows = [
            line(f"α*s_{j + 1}*F_{j + 1}_{k}", far * ties[i, j] * before[j, k],
                 **{"α": far, f"s_{j + 1}": ties[i, j], f"F_{j + 1}_{k}": before[j, k]})
            for j in np.flatnonzero(ties[i])
        ]  # fmt: skip
        own = line(f"(1 - α)*y_{k}", (1 - far) * known[i, k], **{"α": far, f"y_{k}": known[i, k]})
        lead = f"Node {i + 1}, class {k}: a share of its neighbours and its own label"
        math.append(equation(lead, rows, own, total=(f"F_{k}", flow[i, k])))
    whole = flow[i].sum()
    if whole > 0:
        shares = [
            line(f"p_{k} = F_{k}/S", f / whole, **{f"F_{k}": f, "S": whole})
            for k, f in enumerate(flow[i])
        ]
        math.append(equation("Its probability for every class", shares, best="max"))
    return _node(net, i, math)


def _ranked_at(net, before, rank, friends, follow, u, v):
    """The rank of one node, from those of its neighbours one step before."""
    i = nearest(net.places, u, v)
    [whole] = _ranked(net, before, rank, friends, i, follow)
    return _node(net, i, [whole, equation("Its degree", note("edges", friends[i]))])


def _answer(net, step, say, chances, marks, facts, math, ask=None):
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
        math,
        ask,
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
        sent = (smooth @ first).tanh() @ second
        raw = smooth @ sent
        chances = raw.log_chances()
        loss = -chances[rows, net.circle[rows]].mean()
        if step in seen:
            yield _answer(
                net,
                step,
                "Only the ringed nodes have a label. The others are classified through their edges. A cross marks a wrong prediction.",
                np.exp(chances.data),
                {"loss": float(loss.data)},
                {"Weights": str(first.data.size + second.data.size)},
                _mixed(net, smooth.data, sent.data, raw.data, np.exp(chances.data), rows),
                partial(_mixed_at, net, smooth.data, first.data, second.data, raw.data),
            )
        if step < s.steps:
            adam.step(loss + ((first * first).sum() + (second * second).sum()) * s.price)


def _mixed(net, smooth, sent, raw, chances, rows):
    """How the first node without a label gets its class, and the loss of those with one."""
    i = int(np.argmin(net.told))
    k = int(raw[i].argmax())
    near = np.flatnonzero(smooth[i])
    pairs = [(j + 1, smooth[i, j], sent[j, k]) for j in near]
    lead = f"Output of node {i + 1} for class {k}: it sums over itself and its neighbours"
    right = chances[rows, net.circle[rows]]
    return [
        terms(lead, "s_{}*u_{}", pairs, (f"z_{k}", raw[i, k])),
        *softmax(raw[i], k, f"Softmax for node {i + 1}"),
        cross_entropy(right, "Loss of the labelled nodes (cross-entropy)"),
    ]


def spreading(s):
    """Label spreading: the known colours flow along the ties until nothing changes."""
    net = Net(s)
    ties = net.ties / np.sqrt(np.outer(net.ties.sum(axis=1), net.ties.sum(axis=1)))
    known = np.where(net.told[:, None], np.eye(s.circles)[net.circle], 0)
    flow, before = known.copy(), None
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
            [] if before is None else _spread(net, ties, before, known, flow, s.far),
            None if before is None else partial(_spread_at, net, ties, before, known, flow, s.far),
        )
        if done:
            return
        flow, before = new, flow


def _spread(net, ties, before, known, flow, far):
    """The last step for the first node without a label that some label has reached."""
    reached = np.flatnonzero(~net.told & (flow.sum(axis=1) > 0))
    i = int(reached[0]) if len(reached) else int(np.argmax(net.told))
    k = int(flow[i].argmax())
    rows = [
        line(f"α*s_{j + 1}*F_{j + 1}", far * ties[i, j] * before[j, k], **{"α": far, f"s_{j + 1}": ties[i, j], f"F_{j + 1}": before[j, k]})
        for j in np.flatnonzero(ties[i])
    ]  # fmt: skip
    own = line("(1 - α)*y", (1 - far) * known[i, k], α=far, y=known[i, k])
    whole = flow[i].sum()
    return [
        equation(
            f"Node {i + 1}, class {k}: a share of its neighbours and its own label y",
            rows,
            own,
            total=("F", flow[i, k]),
        ),
        equation(
            "Its probability for this class",
            line("p = F/S", flow[i, k] / whole, F=flow[i, k], S=whole),
        ),
    ]


def importance(s):
    """PageRank: where somebody is found who follows ties by chance, for ever."""
    net = Net(s)
    n, step_to = len(net.ties), net.ties / net.ties.sum(axis=1, keepdims=True)
    rank = np.zeros(n)
    rank[0], before = 1.0, None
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
                []
                if before is None
                else _ranked(net, before, rank, friends, int(top[0]), s.follow),
                None
                if before is None
                else partial(_ranked_at, net, before, rank, friends, s.follow),
            )
        if done:
            return
        rank, before = new, rank


def _ranked(net, before, rank, friends, i, follow):
    """The rank of the first node, from the ranks of those that link to it one step before."""
    n = len(rank)
    rows = [
        line(f"d*r_{j + 1}/k_{j + 1}", follow * before[j] / friends[j], **{"d": follow, f"r_{j + 1}": before[j], f"k_{j + 1}": friends[j]})
        for j in np.flatnonzero(net.ties[i])
    ]  # fmt: skip
    jump = line("(1 - d)/n", (1 - follow) / n, d=follow, n=n)
    lead = f"PageRank of node {i + 1}: every neighbour passes its rank r on over its k edges"
    return [equation(lead, rows, jump, total=("r", rank[i]))]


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
                Dial("rate", "Learning rate", 0.03, 0.001, 0.3, fine=True, most=30),
                Dial("price", "Weight decay", 0.0005, 0, 0.05, fine=True, most=1),
                Dial("steps", "Steps", 150, 10, 400, whole=True),
                Dial("seed", "Seed of the weights", 0, 0, 99, whole=True),
            ),
            asks="a node: how it gets its class from its neighbours",
        ),
        "spreading": Method(
            "Label spreading",
            "No trained weights. The known labels are passed along the edges repeatedly and get weaker with distance.",
            spreading,
            (Dial("far", "Spreading factor α", 0.9, 0.05, 0.99),),
            asks="a node: what its neighbours pass on",
        ),
        "importance": Method(
            "PageRank",
            "A different question: which nodes are important? A node is important if important nodes link to it.",
            importance,
            (Dial("follow", "Damping factor", 0.85, 0, 0.99),),
            asks="a node: where its rank comes from",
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
        Example(
            "Weight decay too strong",
            "The penalty outweighs the loss and keeps the weights near zero. The loss ends at ln 3 = 1.1, the value of guessing among three communities.",
            "convolution",
            {"price": 1},
        ),
    ),
    rules=False,
)
