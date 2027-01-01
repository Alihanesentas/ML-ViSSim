"""Networks that remember pictures and find them again from damaged ones."""

import numpy as np

from core.told import equation, largest, line, terms
from labs.lab import Dial, Example, Frame, Lab, Method, cells, number, percent, shown, words

SIDE = 8
# Every line of a picture as eight dots, from the top.
PICTURES = {
    "heart": "01100110 11111111 11111111 11111111 01111110 00111100 00011000 00000000",
    "cross": "11000011 11100111 01111110 00111100 00111100 01111110 11100111 11000011",
    "house": "00011000 00111100 01111110 11111111 01111110 01100110 01100110 01100110",
    "ring": "00111100 01111110 11000011 11000011 11000011 11000011 01111110 00111100",
    "stairs": "11000000 11000000 11110000 11110000 11111100 11111100 11111111 11111111",
    "arrow": "00011000 00111100 01111110 11111111 00011000 00011000 00011000 00011000",
    "stripes": "11111111 00000000 11111111 00000000 11111111 00000000 11111111 00000000",
    "board": "11001100 11001100 00110011 00110011 11001100 11001100 00110011 00110011",
}
KNOWN = np.array(
    [[int(c) for c in text.replace(" ", "")] for text in PICTURES.values()], dtype=float
)
BOX = (0, -0.4, 10, 5.4)


def _tile(picture, left, bottom, size, **more):
    return cells(
        np.reshape(picture, (SIDE, SIDE)),
        [left, bottom, left + size, bottom + size],
        gray=True,
        **more,
    )


def _damaged(s):
    """The pictures to remember, and one of them with some dots turned over."""
    known, rng = KNOWN[: s.count], np.random.default_rng(s.data_seed)
    which = min(s.wanted, s.count) - 1
    seen = known[which].copy()
    dots = rng.choice(seen.size, round(s.damage * seen.size), replace=False)
    seen[dots] = 1 - seen[dots]
    return known, which, seen


def _still(known, seen):
    """What stays the same in every frame: the damaged picture and the known ones below."""
    size = min(9.6 / len(known), 1.35)
    tiles = [_tile(one, 0.2 + i * size, 0, size * 0.88) for i, one in enumerate(known)]
    labels = words(
        [[1.7, 5.0], [7.1, 5.0], [5, 1.62]],
        ["damaged", "activation of the hidden neurons", "stored patterns"],
        color="soft",
    )
    return [_tile(seen, 0.2, 1.9, 2.9), labels, *tiles], size


def _nearest(known, size, found):
    """A mark under the known picture that is most like what was found."""
    alike = 1 - np.abs(known - found).mean(axis=1)
    return words([[0.2 + (alike.argmax() + 0.44) * size, -0.22]], ["▲"], color=0, size=14), float(
        alike.max()
    )


def tied(signs):
    """Hebb's rule: how often two dots agree in the pictures. No dot is tied to itself."""
    ties = signs.T @ signs / signs.shape[1]
    np.fill_diagonal(ties, 0)
    return ties


def _energy(ties, state, energy):
    """The energy as a sum over the pixels, each with what all others say to it."""
    rows = [
        line(f"-s_{i}*h_{i}/2", -s * h / 2, **{f"s_{i}": s, f"h_{i}": h})
        for i, (s, h) in enumerate(zip(state, ties @ state, strict=True), 1)
    ]
    return equation("Energy", largest(rows, 8, energy), total=("E", energy))


def _pull(ties, state, at, wish, before):
    """The weighted sum of one pixel, and what it changes when the pixel follows it."""
    pairs = [(j, t, s) for j, (t, s) in enumerate(zip(ties, state, strict=True), 1) if t]
    k = at + 1
    return [
        terms(f"Pixel {k}, weighted sum of the others", "t_{}*s_{}", pairs, (f"h_{k}", wish), 8),
        equation(
            "Its sign is not the one of the pixel, which flips",
            line(
                f"E = E_old + 2*s_{k}*h_{k}",
                before + 2 * state[at] * wish,
                **{"E_old": before, f"s_{k}": state[at], f"h_{k}": wish},
            ),
        ),
    ]


def hopfield(s):
    """Every pair of dots is tied by how often they agree. Each dot then follows its ties."""
    known, which, seen = _damaged(s)
    signs, state = 2 * known - 1, 2 * seen - 1
    ties = tied(signs)
    still, size = _still(known, seen)
    order, rng = [], np.random.default_rng(s.seed)
    turned, step, frames = 0, 0, []

    def frame(say, at=None, math=None):
        right = float((state == signs[which]).mean())
        energy = float(-0.5 * state @ ties @ state)
        mark, _ = _nearest(known, size, (state + 1) / 2)
        layers = [*still, _tile((state + 1) / 2, 5.6, 1.9, 2.9), mark]
        if at is not None:
            row, column = divmod(at, SIDE)
            layers.append(
                words(
                    [[5.6 + (column + 0.5) * 2.9 / SIDE, 4.8 - (row + 0.5) * 2.9 / SIDE]],
                    ["●"],
                    color=1,
                    size=16,
                )
            )
        return Frame(
            step,
            say,
            layers,
            [(percent(right), "of the pixels correct"), (number(energy), "energy")],
            {"energy": energy},
            {"Flipped pixels": str(turned), "Stored patterns": str(len(known))},
            BOX,
            math or [_energy(ties, state, energy)],
        )

    frames.append(
        frame(
            "Each pixel is set to the sign of the weighted sum of all others. This never increases the energy."
        )
    )
    while True:
        changed = False
        order = rng.permutation(state.size)
        for at in order:
            wish = ties[at] @ state
            if wish * state[at] < 0:
                math = _pull(ties[at], state, at, wish, float(-0.5 * state @ ties @ state))
                state[at], changed = -state[at], True
                turned, step = turned + 1, step + 1
                frames.append(
                    frame(
                        f"The weighted sum disagrees with the pixel in row {at // SIDE + 1}, column {at % SIDE + 1}: it flips.",
                        at,
                        math,
                    )
                )
        if not changed:
            break
    step += 1
    good = np.array_equal(state, signs[which])
    frames.append(
        frame(
            "Converged: no pixel flips any more. "
            + (
                "The stored pattern is restored."
                if good
                else "This is a spurious state, not a stored pattern."
            )
        )
    )
    keep = shown(len(frames) - 1, 80)
    yield from (one for k, one in enumerate(frames) if k in keep)


def shares_of(signs, state, sharp):
    """How much of every known picture goes into the mixture. They add up to 1."""
    likes = sharp * signs @ state / state.size
    chances = np.exp(likes - likes.max())
    return chances / chances.sum()


def _mixed(signs, state, sharp, chances, following):
    """The softmax weights, and the pixel that they change most."""
    likes = signs @ state / state.size
    whole = np.exp(sharp * likes).sum()
    rows = [
        line(f"p_{i} = exp(β*m_{i})/Z", p, **{"β": sharp, f"m_{i}": m, "Z": whole})
        for i, (m, p) in enumerate(zip(likes, chances, strict=True), 1)
    ]
    at = int(np.abs(following - state).argmax())
    return [
        equation("Softmax weights of the stored patterns", rows, best="max"),
        terms(
            f"New value of pixel {at + 1}",
            "p_{}*ξ_{}",
            zip(chances, signs[:, at], strict=True),
            (f"s_{at + 1}", following[at]),
        ),
    ]


def modern(s):
    """All dots at once: a mixture of the known pictures, the more alike the stronger."""
    known, which, seen = _damaged(s)
    signs, state = 2 * known - 1, 2 * seen - 1
    still, size = _still(known, seen)
    for step in range(31):
        chances = shares_of(signs, state, s.sharp)
        following = chances @ signs
        moved = float(np.abs(following - state).max())
        mark, _ = _nearest(known, size, (state + 1) / 2)
        shares = words(
            [[0.2 + (i + 0.44) * size, 1.38] for i in range(len(known))],
            [f"{100 * c:.0f} %" for c in chances],
            color=0,
            size=12,
        )
        right = float((np.sign(state) == signs[which]).mean())
        done = moved < 1e-3 or step == 30
        yield Frame(
            step,
            "Converged."
            if done
            else "The input is compared with every stored pattern, and the patterns are averaged with softmax weights. This is the same operation as attention.",
            [*still, _tile((state + 1) / 2, 5.6, 1.9, 2.9), mark, shares],
            [
                (percent(right), "of the pixels correct"),
                (percent(float(chances.max())), "largest softmax weight"),
            ],
            {"weight of the correct pattern": float(chances[which])},
            {"Largest change": number(moved), "Stored patterns": str(len(known))},
            BOX,
            _mixed(signs, state, s.sharp, chances, following),
        )
        if done:
            return
        state = following


class Machine:
    """A restricted Boltzmann machine: dots on one side, hidden neurons on the other."""

    def __init__(self, hidden, rng):
        self.rng = rng
        self.ties = 0.1 * rng.normal(size=(SIDE**2, hidden))
        self.dots, self.neurons, self.moved = np.zeros(SIDE**2), np.zeros(hidden), None

    def up(self, v):
        return _chance(v @ self.ties + self.neurons)

    def down(self, h):
        return _chance(h @ self.ties.T + self.dots)

    def toss(self, chances):
        return (self.rng.random(chances.shape) < chances) * 1.0

    def learn(self, v, rate, rounds):
        """Contrastive divergence: what is there minus what the machine dreams of."""
        first = self.up(v)
        h = self.toss(first)
        for _ in range(rounds):
            dream = self.toss(self.down(h))
            after = self.up(dream)
            h = self.toss(after)
        there, dreamt = v.T @ first / len(v), dream.T @ after / len(v)
        at = np.unravel_index(np.abs(there - dreamt).argmax(), there.shape)
        self.moved = at, self.ties[at], rate, there[at], dreamt[at]
        self.ties += rate * (v.T @ first - dream.T @ after) / len(v)
        self.moved += (self.ties[at],)
        self.dots += rate * (v - dream).mean(axis=0)
        self.neurons += rate * (first - after).mean(axis=0)

    def energy(self, v):
        """The free energy: low for pictures that the machine finds likely."""
        return -v @ self.dots - np.logaddexp(0, v @ self.ties + self.neurons).sum(axis=-1)


def _sampled(machine, seen):
    """The hidden neuron that the damaged picture turns on most, and the last step of a weight."""
    inner, active = seen @ machine.ties + machine.neurons, machine.up(seen)
    j = int(np.abs(inner).argmax())
    k = j + 1
    rows = [
        line(f"w_{i}*v_{i}", w * v, **{f"w_{i}": w, f"v_{i}": v})
        for i, (w, v) in enumerate(zip(machine.ties[:, j], seen, strict=True), 1)
        if v
    ]
    shift = machine.neurons[j]
    found = [
        equation(
            f"Hidden neuron {k}",
            largest(rows, 8, inner[j] - shift),
            line("c", shift),
            total=(f"z_{k}", inner[j]),
        ),
        equation(
            "Its probability of being on",
            line(f"p_{k} = sigmoid(z_{k})", active[j], **{f"z_{k}": inner[j]}),
        ),
    ]
    if machine.moved:
        (a, b), old, rate, there, dreamt, new = machine.moved
        lead = f"Last update, pixel {a + 1} to neuron {b + 1}"
        found.append(
            equation(lead, line("w = w_old + η*(D - M)", new, w_old=old, η=rate, D=there, M=dreamt))
        )
    return found


def _chance(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def boltzmann(s):
    known, which, seen = _damaged(s)
    rng = np.random.default_rng(s.seed)
    machine, still_size = Machine(s.hidden, rng), _still(known, seen)
    still, size = still_size
    batch, others = np.repeat(known, 4, axis=0), (rng.random((200, SIDE**2)) < 0.5) * 1.0
    keep = shown(s.steps, 60)
    for k in range(s.steps + 1):
        if k in keep:
            again = known
            for _ in range(3):
                again = machine.down(machine.up(again))
            guess = seen
            for _ in range(5):
                guess = machine.down(machine.up(guess))
            right = float((np.round(guess) == known[which]).mean())
            lost = float(np.abs(again - known).mean())
            gap = float(machine.energy(others).mean() - machine.energy(known).mean())
            mark, _ = _nearest(known, size, guess)
            yield Frame(
                k,
                "Trained with contrastive divergence: pixels activate hidden neurons, which reconstruct the pixels.",
                [*still, _tile(guess, 5.6, 1.9, 2.9), mark],
                [(percent(right), "of the pixels correct"), (number(lost), "reconstruction error")],
                {"reconstruction error": lost, "energy gap to random patterns": gap},
                {
                    "Hidden neurons": str(s.hidden),
                    "Weights": str(machine.ties.size + SIDE**2 + s.hidden),
                },
                BOX,
                _sampled(machine, seen),
            )
        if k < s.steps:
            machine.learn(batch, s.rate, s.rounds)


SEED = Dial("seed", "Seed of the method", 0, 0, 99, whole=True)

PATTERNS = Lab(
    "Associative memory (Hopfield)",
    "Three networks store some 8 × 8 patterns. Then they get one of them with many flipped pixels and have to restore it.",
    {
        "hopfield": Method(
            "Hopfield network",
            "Every pixel is connected to every other one. Pixels are updated one at a time, and the energy falls until a minimum is reached, ideally a stored pattern.",
            hopfield,
            (SEED,),
        ),
        "modern": Method(
            "Modern Hopfield network",
            "Averages all stored patterns, weighted by a softmax of their similarity to the input. Much higher capacity, and equivalent to attention.",
            modern,
            (Dial("sharp", "Inverse temperature β", 12, 1, 60, fine=True, least=0.01, most=1000),),
        ),
        "boltzmann": Method(
            "Restricted Boltzmann machine (RBM)",
            "Visible pixels and hidden neurons with random activations. It is trained to generate the patterns it was shown.",
            boltzmann,
            (
                Dial("hidden", "Hidden neurons", 24, 2, 64, whole=True),
                Dial("rate", "Learning rate", 0.2, 0.01, 1, fine=True, most=50),
                Dial("rounds", "Gibbs steps (CD-k)", 1, 1, 10, whole=True),
                Dial("steps", "Training steps", 600, 10, 1500, whole=True),
                SEED,
            ),
        ),
    },
    (
        Dial("count", "Patterns to store", 3, 1, len(KNOWN), whole=True),
        Dial("wanted", "Corrupted pattern", 1, 1, len(KNOWN), whole=True),
        Dial("damage", "Flipped pixels", 0.2, 0, 0.5, most=1, why="it is a share of the pixels"),
        Dial("data_seed", "Seed of the corruption", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "Restoring a pattern",
            "A fifth of the heart is corrupted. The network moves back to the stored pattern pixel by pixel.",
            "hopfield",
        ),
        Example(
            "Over capacity",
            "Eight patterns are too many for 64 pixels with pairwise weights. It converges to a mixture that was never stored.",
            "hopfield",
            {"count": 8},
        ),
        Example(
            "The same eight, modern Hopfield network",
            "It compares the input with whole patterns and finds the correct one.",
            "modern",
            {"count": 8, "sharp": 30},
        ),
        Example(
            "Training an RBM",
            "Before training the reconstruction is random. The better the RBM models the patterns, the better it restores the corrupted one.",
            "boltzmann",
        ),
        Example(
            "Three quarters of the pixels flipped",
            "A pattern and its negative have the same energy. With more than half of the pixels flipped the negative is closer, so the network converges to it and not one pixel is correct.",
            "hopfield",
            {"damage": 0.75},
        ),
    ),
    rules=False,
)
