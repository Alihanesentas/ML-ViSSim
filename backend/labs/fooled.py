"""Changes to a picture that hardly matter to an eye, and turn the answer of a network around."""

from functools import lru_cache

import numpy as np

from core.losses import share, softmax
from core.told import equation, line
from labs.flat import Flat, Steps, chances
from labs.lab import Choice, Dial, Example, Frame, Lab, Method, cells, lines, percent, words
from labs.pictures import SIDE, pictures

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
    return np.sign(steepness(net, x, y, want)) * (1 if want is None else -1)


def steepness(net, x, y, want):
    """How the loss changes with every dot."""
    seen = net.through(x)
    goal = y if want is None else np.full(len(x), want)
    return net.slopes(seen, chances(seen[-1]) - ANSWERS[goal], "input")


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


def _pixel(dot):
    row, column = divmod(int(dot), SIDE)
    return f"row {row + 1}, column {column + 1}"


def _moved(attack, net, x, before, now, y, want, s, step):
    """How the attack has changed one digit in its last step, for the three dots that matter most."""
    if attack is dot_by_dot:
        changed = np.flatnonzero(before != now)
        if not len(changed):
            return []
        k, goal = changed[0], y if want is None else np.array([want])
        old, new = (float(chances(net(one[None]))[0, goal[0]]) for one in (before, now))
        lead = f"Pixel in {_pixel(k)}: from {before[k]:.2f} to {now[k]:.0f}. Loss of class {goal[0]} before and after"
        return [
            equation(
                lead,
                line("-log(p_old)", -np.log(max(old, 1e-300)), p_old=max(old, 1e-300)),
                line("-log(p_new)", -np.log(max(new, 1e-300)), p_new=max(new, 1e-300)),
            )
        ]
    if attack is nearest_border:
        return _crossed(net, before, now, y, want)
    most = s.most / SHADES
    small = attack in (in_small_steps, for_another)
    if attack is by_chance:
        slope = np.random.default_rng([s.seed, 5]).choice(
            [-1.0, 1.0], (len(new_digits()[1]), SIDE**2)
        )[s.row]
        lead = "Random sign c for every pixel, three of 64"
    else:
        other = trained(s.net, s.seed + 100) if attack is for_another else net
        slope = steepness(other, (before if small else x)[None], y, want)[0]
        lead = "The gradient g of the loss gives every pixel its direction, three of 64"
    sign, found = "+" if want is None or attack is by_chance else "-", []
    if small:
        k = int(np.argsort(-np.abs(slope), kind="stable")[0])
        step_, lowest, highest = most / 8, max(x[k] - most, 0), min(x[k] + most, 1)
        moved = before[k] + (1 if sign == "+" else -1) * step_ * np.sign(slope[k])
        return [
            equation(
                f"Pixel in {_pixel(k)}, which has the largest gradient g of the loss",
                line(f"v = u {sign} a*sign(g)", moved, u=before[k], a=step_, g=slope[k]),
            ),
            equation(
                "Back to at most ε away from its first value x, and between 0 and 1",
                line("l = max(x - ε, 0)", lowest, x=x[k], ε=most),
                line("h = min(x + ε, 1)", highest, x=x[k], ε=most),
                line("u_new = min(max(v, l), h)", now[k], v=moved, l=lowest, h=highest),
            ),
        ]
    for i, k in enumerate(np.argsort(-np.abs(slope), kind="stable")[:3], 1):
        letter = "c" if attack is by_chance else "g"
        way = f"{sign} a*sign({letter}_{i})"
        names = {f"{letter}_{i}": slope[k], "a": step / 10 * most, f"x_{i}": x[k]}
        found.append(line(f"min(max(x_{i} {way}, 0), 1)", now[k], **names))
    return [equation(lead, *found)]


def _crossed(net, before, now, y, want):
    """The nearest border of one digit, as if it were straight, and the step across it."""
    if (before == now).all():
        return []
    seen = net.through(before[None])
    said, best = seen[-1][0], None
    for other in range(10) if want is None else (want,):
        first = y[0] if want is None else int(said.argmax())
        slope = net.slopes(seen, (ANSWERS[other] - ANSWERS[first])[None], "input")[0]
        size = np.abs(slope).sum()
        if first == other or size <= 0:
            continue
        far = (said[first] - said[other]) / size
        if best is None or far < best[0]:
            best = far, first, other, slope, size
    far, first, other, slope, size = best
    k = int(np.abs(slope).argmax())
    names = {f"o_{first}": said[first], f"o_{other}": said[other], "G": size}
    moved = before[k] + 1.02 * (far + 0.001) * np.sign(slope[k])
    return [
        equation(
            f"Distance to the boundary with class {other}, G is the sum of the absolute gradients",
            line(f"d = (o_{first} - o_{other})/G", far, **names),
        ),
        equation(
            f"Step of the pixel in {_pixel(k)}",
            line("v = x_old + 1.02*(d + 0.001)*sign(g)", moved, x_old=before[k], d=far, g=slope[k]),
            line("x = min(max(v, 0), 1)", now[k], v=moved),
        ),
    ]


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
        return {"Median needed": f"{int(np.median(needed))} pixels"}
    size = np.abs(steps[-1] - x).max(axis=1)[rows] * SHADES
    return {"Median needed": f"{np.median(size):.1f} shades"}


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
            words([(2.55, 3.95), (5.2, 6.35), (10.8, 6.35)], [f"true class {digit}", "+", "="]),
            words([(8, 3.95)], ["perturbation"], color="soft", size=12),
            *_bars(before, -0.4, lambda _k: "soft"),
            words([(1.27 + 1.5 * k, 0.4) for k in range(10)], [str(k) for k in range(10)], size=14),
        ]  # fmt: skip
        steps = list(attack(net, x, y, want, s))
        smallest = attack in (dot_by_dot, nearest_border)
        enough = _enough(net, steps, x, y, want, attack is dot_by_dot) if smallest else {}
        s.row = one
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
                words([(13.45, 3.95)], [f"predicted {guess}"], color="ink" if guess == digit else "bad", size=15),
                *_bars(sure, 0.04, lambda k, bad=guess != digit, top=guess: "bad" if bad and k == top else None),
            ]  # fmt: skip
            yield Frame(
                step,
                _say(digit, guess, want, step, step == len(steps) - 1, size),
                layers,
                [
                    (percent(float(sure[digit])), f"predicted probability of {digit}"),
                    (percent(left), "accuracy on 497 test digits under attack")
                    if want is None
                    else (percent(taken), f"of all other digits are classified as {want}"),
                ],
                {
                    "predicted probability, in %": {
                        f"{digit}": 100 * float(sure[digit]),
                        f"{rival}": 100 * float(sure[rival]),
                    }
                    if want is not None
                    else 100 * float(sure[digit]),
                    "test digits, in %": 100 * (left if want is None else taken),
                },
                {
                    "Largest change of a pixel (L∞)": f"{size:.1f} of {SHADES} shades",
                    "Changed pixels": f"{int((np.abs(added) > 1e-9).sum())} of {SIDE**2}",
                    "Accuracy without attack": percent(float((clean == y).mean())),
                    **enough,
                },
                BOX,
                _worked(
                    attack,
                    net,
                    x[one],
                    steps[max(step - 1, 0)][one],
                    now[one],
                    said[one],
                    y[[one]],
                    want,
                    s,
                    step,
                )
                + [
                    share(
                        int((told == y).sum()), len(y), "Accuracy on all test digits under attack"
                    )
                ],
            )

    return run


def _worked(attack, net, x, before, now, scores, y, want, s, step):
    moved = _moved(attack, net, x, before, now, y, want, s, step) if step else []
    return [*moved, *softmax(scores, int(y[0]), "Softmax of the changed digit")]


def _say(digit, guess, want, step, over, size):
    if step == 0:
        return f"The network classifies the {digit} correctly."
    if guess == digit:
        if over:
            return f"Still classified as {digit}. The network is robust against a perturbation of this size."
        return "Every pixel moves a little in the direction that increases the loss."
    if want is not None and guess != want:
        return f"No longer classified as {digit}, but {guess} is not the target class."
    small = (
        "only a few pixels have changed"
        if size > 8
        else f"no pixel has changed by more than {size:.1f} of {SHADES} shades"
    )
    return f"The image still looks like a {digit}, and the network predicts {guess}. In this image {small}."  # fmt: skip


MOST = Dial("most", "Maximum change ε, in shades of 16", 3.2, 0.2, 6)
DIGITS = {name: str(k) for k, name in enumerate(NAMES)}

FOOLED = Lab(
    "Adversarial examples",
    "Left: a test digit. Middle: the perturbation (blue makes a pixel lighter, orange darker). Right: the sum. Below, the class probabilities before (gray) and after (coloured). The images have only 8 × 8 pixels, so the change is visible. In a photo with a million pixels it would not be.",
    {
        "small": Method(
            "Projected gradient descent (PGD)",
            "Many small steps along the sign of the input gradient, projected back to the allowed range ε after each step.",
            _frames(in_small_steps),
            (MOST,),
        ),
        "once": Method(
            "Fast gradient sign method (FGSM)",
            "One step: the gradient is computed once, and every pixel moves by ε in its direction.",
            _frames(in_one_step),
            (MOST,),
        ),
        "border": Method(
            "DeepFool",
            "Looks for the smallest perturbation that crosses the nearest decision boundary, and stops as soon as the class changes.",
            _frames(nearest_border),
        ),
        "dots": Method(
            "Few-pixel attack",
            "Greedy: every pixel is tested in black and in white, the most harmful change is kept, and the search repeats.",
            _frames(dot_by_dot),
            (Dial("dots", "Maximum number of pixels", 6, 1, 15, whole=True),),
        ),
        "another": Method(
            "Transfer attack",
            "The perturbation is computed with PGD on a second network with other initial weights, and then applied to this one.",
            _frames(for_another),
            (MOST,),
        ),
        "chance": Method(
            "Random noise",
            "Every pixel changes by ±ε at random. The same size as the other attacks.",
            _frames(by_chance),
            (MOST,),
        ),
    },
    (
        Choice("digit", "True digit", {"three": "3", **{k: v for k, v in DIGITS.items() if k != "three"}}),
        Dial("which", "Test example", 0, 0, 40, whole=True),
        Choice("want", "Target class", {"any": "any other class", **DIGITS}),
        Choice("net", "Network", {"usual": "32 neurons", "hard": "32 neurons, adversarially trained", "straight": "linear (no hidden layer)"}),
        Dial("seed", "Seed of the network", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "A 3 classified as an 8",
            "No pixel changes by more than 3.2 of 16 shades. The 3 is still readable, and the network is almost certain of an 8. This works for 96 % of all test threes (median of 8 networks).",
            "small",
            {"want": "eight"},
        ),
        Example(
            "Random noise of the same size",
            "Random changes of the same size leave 91 % accuracy. Along the gradient it is less than 1 %. What matters is the direction in the 64-dimensional input space, not the size.",
            "chance",
        ),
        Example(
            "One-pixel attack",
            "One pixel is set to white, and the 3 is misclassified. For half of all digits two pixels are enough.",
            "dots",
        ),
        Example(
            "Smallest perturbation",
            "Stops as soon as the predicted class changes. For half of all digits 1.5 shades are enough, less than a tenth of the range from black to white.",
            "border",
        ),
        Example(
            "Adversarial training",
            "This network was trained on attacked images only. At ε = 3.2 its accuracy is 44 % instead of zero. The cost: 95 % on clean digits instead of 98 %.",
            "small",
            {"net": "hard"},
        ),
        Example(
            "Robust against one attack only",
            "The adversarially trained network under the few-pixel attack. It is now weaker than the ordinary one: for half of the digits one pixel is enough. Robustness against one type of perturbation does not carry over to others.",
            "dots",
            {"net": "hard"},
        ),
        Example(
            "Transfer attack",
            "The perturbation was computed on another network and works here too: 2 % accuracy is left. An attacker does not need access to the model.",
            "another",
        ),
    ),
    rules=False,
)  # fmt: skip
