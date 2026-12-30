"""Networks that remember pictures and find them again from damaged ones."""

import numpy as np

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
        ["damaged", "what the network sees in it", "the pictures it has learned"],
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


def hopfield(s):
    """Every pair of dots is tied by how often they agree. Each dot then follows its ties."""
    known, which, seen = _damaged(s)
    signs, state = 2 * known - 1, 2 * seen - 1
    ties = tied(signs)
    still, size = _still(known, seen)
    order, rng = [], np.random.default_rng(s.seed)
    turned, step, frames = 0, 0, []

    def frame(say, at=None):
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
            [(percent(right), "of the dots are right"), (number(energy), "energy")],
            {"energy": energy},
            {"Dots turned over": str(turned), "Pictures learned": str(len(known))},
            BOX,
        )

    frames.append(
        frame("Every dot looks at all others and follows them. No dot can make the energy rise.")
    )
    while True:
        changed = False
        order = rng.permutation(state.size)
        for at in order:
            wish = ties[at] @ state
            if wish * state[at] < 0:
                state[at], changed = -state[at], True
                turned, step = turned + 1, step + 1
                frames.append(
                    frame(
                        f"The others outvote the dot in row {at // SIDE + 1}, column {at % SIDE + 1}: it turns over.",
                        at,
                    )
                )
        if not changed:
            break
    step += 1
    good = np.array_equal(state, signs[which])
    frames.append(
        frame(
            "No dot wants to turn over any more. "
            + (
                "The picture is found again."
                if good
                else "This is a picture that nobody has taught it."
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
            "Nothing changes any more."
            if done
            else "It compares what it sees with every known picture and mixes them by how alike they are. This is what attention does.",
            [*still, _tile((state + 1) / 2, 5.6, 1.9, 2.9), mark, shares],
            [
                (percent(right), "of the dots are right"),
                (percent(float(chances.max())), "sure of one picture"),
            ],
            {"share of the wanted picture": float(chances[which])},
            {"Largest change": number(moved), "Pictures learned": str(len(known))},
            BOX,
        )
        if done:
            return
        state = following


class Machine:
    """A restricted Boltzmann machine: dots on one side, hidden neurons on the other."""

    def __init__(self, hidden, rng):
        self.rng = rng
        self.ties = 0.1 * rng.normal(size=(SIDE**2, hidden))
        self.dots, self.neurons = np.zeros(SIDE**2), np.zeros(hidden)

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
        self.ties += rate * (v.T @ first - dream.T @ after) / len(v)
        self.dots += rate * (v - dream).mean(axis=0)
        self.neurons += rate * (first - after).mean(axis=0)

    def energy(self, v):
        """The free energy: low for pictures that the machine finds likely."""
        return -v @ self.dots - np.logaddexp(0, v @ self.ties + self.neurons).sum(axis=-1)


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
                "Dots wake hidden neurons, and those draw the dots again. It learns until its own dreams look like the pictures.",
                [*still, _tile(guess, 5.6, 1.9, 2.9), mark],
                [(percent(right), "of the dots are right"), (number(lost), "off when drawn again")],
                {"off when drawn again": lost, "energy below random pictures": gap},
                {
                    "Hidden neurons": str(s.hidden),
                    "Weights": str(machine.ties.size + SIDE**2 + s.hidden),
                },
                BOX,
            )
        if k < s.steps:
            machine.learn(batch, s.rate, s.rounds)


SEED = Dial("seed", "Seed of the method", 0, 0, 99, whole=True)

PATTERNS = Lab(
    "Remembering pictures",
    "Three networks learn some pictures of 8 × 8 dots. Then they see one of them with many dots turned over, and have to find it again.",
    {
        "hopfield": Method(
            "Hopfield network",
            "All dots are tied to each other. One after the other follows the vote of the rest, and the energy can only fall, down to a picture it remembers.",
            hopfield,
            (SEED,),
        ),
        "modern": Method(
            "Modern Hopfield network",
            "Mixes all known pictures by how alike they are to what it sees. It can hold far more pictures, and works like attention.",
            modern,
            (Dial("sharp", "Sharpness", 12, 1, 60, fine=True),),
        ),
        "boltzmann": Method(
            "Boltzmann machine (RBM)",
            "Dots on one side, hidden neurons on the other, and chance between them. It learns to dream the pictures it was shown.",
            boltzmann,
            (
                Dial("hidden", "Hidden neurons", 24, 2, 64, whole=True),
                Dial("rate", "Learning rate", 0.2, 0.01, 1, fine=True),
                Dial("rounds", "Rounds of a dream", 1, 1, 10, whole=True),
                Dial("steps", "Steps", 600, 10, 1500, whole=True),
                SEED,
            ),
        ),
    },
    (
        Dial("count", "Pictures to learn", 3, 1, len(KNOWN), whole=True),
        Dial("wanted", "The picture that is damaged", 1, 1, len(KNOWN), whole=True),
        Dial("damage", "Dots turned over", 0.2, 0, 0.5),
        Dial("data_seed", "Seed of the damage", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "Found again",
            "A fifth of the heart is damaged. Dot by dot, the network walks back to what it remembers.",
            "hopfield",
        ),
        Example(
            "Too many pictures",
            "Eight pictures are too many for 64 dots that are tied in pairs. It ends in a mixture that nobody has taught it.",
            "hopfield",
            {"count": 8},
        ),
        Example(
            "The same eight, a newer network",
            "It compares with every picture as a whole, and finds the right one.",
            "modern",
            {"count": 8, "sharp": 30},
        ),
        Example(
            "Learning to dream",
            "At first the machine knows nothing. The clearer its dreams, the better it repairs the picture.",
            "boltzmann",
        ),
    ),
    rules=False,
)
