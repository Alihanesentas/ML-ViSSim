"""Changes to a picture that hardly matter to an eye, and turn the answer of a network around."""

from functools import lru_cache

import numpy as np

from labs.digits import SIDE, pictures
from labs.flat import Flat, Steps, chances
from labs.lab import Choice, Dial, Example, Frame, Lab, Method, cells, lines, percent, words

NAMES = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
SHADES = 16  # how many steps there are from black to white in these pictures
LEARN = 1300  # the digits to learn from. The other 497 are new
ROWS, STEPS, RATE = 48, 500, 0.01
AGAINST = 3.2 / SHADES  # how large the changes are that the hardened network practises with
MANY = 20  # small steps
ANSWERS = np.eye(10)


def new_digits():
    x, y = pictures()
    return x[LEARN:], y[LEARN:]


def downhill(net, x, y, want):
    """Which way every dot has to go: away from the right answer, or towards the wanted one."""
    seen = net.through(x)
    goal = y if want is None else np.full(len(x), want)
    slope = net.slopes(seen, chances(seen[-1]) - ANSWERS[goal], "input")
    return np.sign(slope) * (1 if want is None else -1)


@lru_cache(maxsize=16)
def trained(kind, seed):
    """A network that reads digits. The hardened one only ever sees pictures that were changed against it."""
    x, y = pictures()
    x, y = x[:LEARN], y[:LEARN]
    rng = np.random.default_rng([seed, 11])
    net = Flat((SIDE**2, 10) if kind == "straight" else (SIDE**2, 32, 10), rng)
    adam = Steps(len(net.w), RATE)
    for _ in range(STEPS):
        some = rng.integers(0, len(x), ROWS)
        sees = x[some]
        if kind == "hard":
            sees = np.clip(sees + rng.uniform(-AGAINST, AGAINST, sees.shape), 0, 1)
            for _ in range(5):
                sees = sees + AGAINST / 2 * downhill(net, sees, y[some], None)
                sees = np.clip(np.clip(sees, x[some] - AGAINST, x[some] + AGAINST), 0, 1)
        seen = net.through(sees)
        pull = (chances(seen[-1]) - ANSWERS[y[some]]) / ROWS
        net.w = net.w + adam.step(net.slopes(seen, pull))
    return net


# Every attack yields all new digits after each of its steps.


def in_one_step(net, x, y, want, s):
    way = downhill(net, x, y, want)
    for k in range(11):
        yield np.clip(x + k / 10 * s.most / SHADES * way, 0, 1)


def in_small_steps(net, x, y, want, s):
    most, now = s.most / SHADES, x
    yield now
    for _ in range(MANY):
        now = now + most / 8 * downhill(net, now, y, want)
        now = np.clip(np.clip(now, x - most, x + most), 0, 1)
        yield now


def for_another(net, x, y, want, s):
    """The small steps are worked out with a network that learned from another beginning."""
    yield from in_small_steps(trained(s.net, s.seed + 100), x, y, want, s)


def by_chance(net, x, y, want, s):
    way = np.random.default_rng([s.seed, 5]).choice([-1.0, 1.0], x.shape)
    for k in range(11):
        yield np.clip(x + k / 10 * s.most / SHADES * way, 0, 1)


def nearest_border(net, x, y, want, s):
    """DeepFool: the border to every other answer is taken to be straight, and the nearest one is crossed."""
    now = x.copy()
    yield now
    for _ in range(12):
        seen = net.through(now)
        said = seen[-1]
        busy = said.argmax(axis=1) == y if want is None else said.argmax(axis=1) != want
        if not busy.any():
            return
        best, step = np.full(len(x), np.inf), np.zeros_like(x)
        for other in range(10) if want is None else (want,):
            # How far the other answer is behind, and how that changes with every dot.
            ahead = said[np.arange(len(x)), y] - said[:, other]
            if want is not None:
                ahead = said.max(axis=1) - said[:, other]
            first = y if want is None else said.argmax(axis=1)
            slope = net.slopes(seen, ANSWERS[np.full(len(x), other)] - ANSWERS[first], "input")
            size = np.abs(slope).sum(axis=1)
            far = np.where((first != other) & (size > 0), ahead / np.maximum(size, 1e-12), np.inf)
            nearer = far < best
            step[nearer] = (far[nearer, None] + 1e-3) * np.sign(slope[nearer])
            best = np.minimum(best, far)
        now = np.where(busy[:, None], np.clip(now + 1.02 * step, 0, 1), now)
        yield now


def dot_by_dot(net, x, y, want, s):
    """Every dot is tried in black and in white, and the one that does the most harm stays changed."""
    now, rows = x.copy(), np.arange(len(x))
    yield now
    for _ in range(s.dots):
        table, shift = net.parts()[0]
        said = net(now)
        first = now @ table + shift
        best, change = np.full(len(x), np.inf), np.full((len(x), 2), -1.0)
        for dot in range(SIDE**2):
            for value in (0.0, 1.0):
                # Only one number that goes in is another one, so the first sums need not be done again.
                into = first + (value - now[:, [dot]]) * table[dot]
                after = into if len(net.shapes) == 1 else np.tanh(into) @ net.parts()[1][0]
                after = after if len(net.shapes) == 1 else after + net.parts()[1][1]
                logs = after - np.log(np.exp(after - after.max(axis=1, keepdims=True)).sum(axis=1))[:, None] - after.max(axis=1, keepdims=True)  # fmt: skip
                left = logs[rows, y] if want is None else -logs[:, want]
                nearer = left < best
                change[nearer] = dot, value
                best = np.minimum(best, left)
        busy = said.argmax(axis=1) == y if want is None else said.argmax(axis=1) != want
        now = now.copy()
        now[rows[busy], change[busy, 0].astype(int)] = change[busy, 1]
        yield now


BOX = (0, 0, 16, 9)
TALL = 2.5


def _bars(sure, left, color):
    """One bar for each answer."""
    layers = []
    for k, part in enumerate(sure):
        x = 1.25 + 1.5 * k + left
        box = [x, 0.75, x + 0.36, 0.75 + TALL * max(float(part), 0.004)]
        tint = color(k)
        layers.append(cells([[1]], box, tint=tint, alpha=1 if tint != "soft" else 0.5))
    return layers


def _enough(net, steps, x, y, want, dots):
    """How much is needed for half of the digits, if the attack looks for the smallest change."""
    rows = (net(x).argmax(axis=1) == y) & (y != (-1 if want is None else want))
    if dots:
        needed = (np.abs(steps[-1] - x) > 1e-9).sum(axis=1)[rows]
        return {"Enough for half of them": f"{int(np.median(needed))} dots"}
    size = np.abs(steps[-1] - x).max(axis=1)[rows] * SHADES
    return {"Enough for half of them": f"{np.median(size):.1f} shades"}


def _frames(attack):
    def run(s):
        net = trained(s.net, s.seed)
        x, y = new_digits()
        digit = NAMES.index(s.digit)
        mine = np.flatnonzero(y == digit)
        clean = net(x).argmax(axis=1)
        good = mine[clean[mine] == digit]
        good = good if len(good) else mine
        one = good[s.which % len(good)]
        want = None if s.want in ("any", s.digit) else NAMES.index(s.want)
        before = chances(net(x[[one]]))[0]
        first = [
            cells(x[one].reshape(SIDE, SIDE), [0.5, 4.3, 4.6, 8.4], gray=True),
            words([(2.55, 3.95), (5.2, 6.35), (10.8, 6.35)], [f"a {digit}", "+", "="]),
            words([(8, 3.95)], ["the change"], color="soft", size=12),
            *_bars(before, -0.4, lambda _k: "soft"),
            words([(1.27 + 1.5 * k, 0.4) for k in range(10)], [str(k) for k in range(10)], size=14),
        ]  # fmt: skip
        steps = list(attack(net, x, y, want, s))
        smallest = attack in (dot_by_dot, nearest_border)
        enough = _enough(net, steps, x, y, want, attack is dot_by_dot) if smallest else {}
        for step, now in enumerate(steps):
            said = net(now)
            sure = chances(said[[one]])[0]
            guess = int(sure.argmax())
            added = now[one] - x[one]
            size = float(np.abs(added).max()) * SHADES
            told = said.argmax(axis=1)
            left = float((told == y).mean())
            taken = float((told == want)[y != want].mean()) if want is not None else None
            rival = (
                want if want is not None else int(np.argsort(sure)[-1 if guess != digit else -2])
            )
            layers = [
                *first,
                cells((added / max(np.abs(added).max(), s.most / SHADES if hasattr(s, "most") else 1e-9, 1e-9)).reshape(SIDE, SIDE), [5.95, 4.3, 10.05, 8.4], alpha=1),
                lines([[(5.95, 4.3), (10.05, 4.3), (10.05, 8.4), (5.95, 8.4), (5.95, 4.3)]], "soft", width=1, alpha=0.4),
                cells(now[one].reshape(SIDE, SIDE), [11.4, 4.3, 15.5, 8.4], gray=True),
                words([(13.45, 3.95)], [f"it says {guess}"], color="ink" if guess == digit else "bad", size=15),
                *_bars(sure, 0.04, lambda k, bad=guess != digit, top=guess: "bad" if bad and k == top else None),
            ]  # fmt: skip
            yield Frame(
                step,
                _say(digit, guess, want, step, step == len(steps) - 1, size),
                layers,
                [
                    (percent(float(sure[digit])), f"sure that it is a {digit}"),
                    (percent(left), "of 497 new digits are still right")
                    if want is None
                    else (percent(taken), f"of all other digits are read as {want}"),
                ],
                {
                    "sure of its answer in %": {
                        f"{digit}": 100 * float(sure[digit]),
                        f"{rival}": 100 * float(sure[rival]),
                    }
                    if want is not None
                    else 100 * float(sure[digit]),
                    "new digits in %": 100 * (left if want is None else taken),
                },
                {
                    "Largest change of a dot": f"{size:.1f} of {SHADES} shades",
                    "Changed dots": f"{int((np.abs(added) > 1e-9).sum())} of {SIDE**2}",
                    "Right before that": percent(float((clean == y).mean())),
                    **enough,
                },
                BOX,
            )

    return run


def _say(digit, guess, want, step, over, size):
    if step == 0:
        return f"The network reads the {digit} without trouble."
    if guess == digit:
        if over:
            return f"It still says {digit}. This network does not fall for a change of this size."
        return "Every dot moves a little, each in the direction that hurts the most."
    if want is not None and guess != want:
        return f"It no longer says {digit}, but {guess} is not what was wanted."
    small = (
        "a few dots have changed"
        if size > 8
        else f"no dot has changed by more than {size:.1f} of {SHADES} shades"
    )
    return f"You still see a {digit}, and the network says {guess}. In this picture {small}."  # fmt: skip


MOST = Dial("most", "Most a dot may change, in shades of 16", 3.2, 0.2, 6)
DIGITS = {name: str(k) for k, name in enumerate(NAMES)}

FOOLED = Lab(
    "Fooling a network",
    "On the left is a digit the network has never seen, in the middle what is added to it (blue makes a dot lighter, orange darker), and on the right the sum. Below stands how sure the network is of each answer, gray before and coloured after. The large pictures have 8 by 8 dots, so you can see the change. In a photo with a million dots you could not.",
    {
        "small": Method(
            "Many small steps (PGD)",
            "The slope says for each dot whether lighter or darker hurts more. All dots take a small step, and the slope is asked again.",
            _frames(in_small_steps),
            (MOST,),
        ),
        "once": Method(
            "One step (FGSM)",
            "The slope is asked only once. Each dot then goes all the way in its direction.",
            _frames(in_one_step),
            (MOST,),
        ),
        "border": Method(
            "Over the nearest border (DeepFool)",
            "It looks for the smallest change that is enough, and stops as soon as the answer is another one.",
            _frames(nearest_border),
        ),
        "dots": Method(
            "Only a few dots",
            "Each dot is tried in black and in white. The one that hurts the most stays changed, and then the next one is looked for.",
            _frames(dot_by_dot),
            (Dial("dots", "Dots it may change", 6, 1, 15, whole=True),),
        ),
        "another": Method(
            "Made for another network",
            "The small steps are worked out with a second network that learned from another beginning. This one was never asked.",
            _frames(for_another),
            (MOST,),
        ),
        "chance": Method(
            "Pure chance",
            "Every dot becomes lighter or darker by lot. The change is as large as with the others.",
            _frames(by_chance),
            (MOST,),
        ),
    },
    (
        Choice("digit", "The digit you see", {"three": "3", **{k: v for k, v in DIGITS.items() if k != "three"}}),
        Dial("which", "Which one of them", 0, 0, 40, whole=True),
        Choice("want", "What the network shall say", {"any": "Anything else", **DIGITS}),
        Choice("net", "The network", {"usual": "32 neurons", "hard": "32 neurons, hardened against changes", "straight": "No hidden neurons"}),
        Dial("seed", "Seed of the network", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "A three that is read as an eight",
            "No dot changes by more than 3.2 of 16 shades. You still see the 3, and the network is almost certain of an 8. Of all new threes 96 % can be turned into an 8 like that (middle of 8 networks).",
            "small",
            {"want": "eight"},
        ),
        Example(
            "The same size, by chance",
            "Changes just as large, but by lot: 91 % of all digits are still right. With the slope it is less than 1 %. Not the size does the harm but the direction, in 64 dots at once.",
            "chance",
        ),
        Example(
            "One dot is enough",
            "A single dot becomes white, and the 3 is read as something else. For half of all digits two dots are enough.",
            "dots",
        ),
        Example(
            "A smallest change",
            "It stops as soon as the answer is another one. For half of all digits 1.5 shades are enough, less than a tenth of the way from black to white.",
            "border",
        ),
        Example(
            "Hardened",
            "This network has only ever seen pictures that were changed against it. At 3.2 shades 44 % are still right instead of none. The price: of unchanged digits it reads 95 % and not 98 %.",
            "small",
            {"net": "hard"},
        ),
        Example(
            "Hardened against the wrong thing",
            "The same hardened network, and only single dots change. Now it is weaker than the usual one: for half of the digits one dot is enough. It has learned to withstand one kind of change, not every kind.",
            "dots",
            {"net": "hard"},
        ),
        Example(
            "It was never asked",
            "The change was worked out with another network, and it fools this one too: 2 % are left. Whoever wants to fool a network does not need to know it.",
            "another",
        ),
    ),
    rules=False,
)  # fmt: skip
