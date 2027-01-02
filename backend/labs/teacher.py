"""A small network learns from what a large one says, and not only from the right answers."""

from functools import lru_cache

import numpy as np

from core.losses import share
from core.told import equation, line
from labs.flat import Flat, Steps, chances
from labs.lab import (
    Choice,
    Dial,
    Example,
    Frame,
    Lab,
    Method,
    cells,
    lines,
    percent,
    shown,
    words,
)
from labs.pictures import SIDE, pictures

LEARN, ROWS, RATE = 1300, 48, 0.01
LARGE = 64  # neurons of the teacher
NAMES = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
ANSWERS = np.eye(10)


def data():
    x, y = pictures()
    return x[:LEARN], y[:LEARN], x[LEARN:], y[LEARN:]


def lesson(said, wanted, heat):
    """How the cost changes with the student's numbers. Both sides are made softer by the same heat.
    The slopes shrink with its square, so they are made as much larger again."""
    return (chances(said / heat) - wanted) * heat / len(said)


@lru_cache(maxsize=4)
def the_teacher(seed):
    x, y, *_ = data()
    rng = np.random.default_rng([seed, 71])
    net = Flat((SIDE**2, LARGE, 10), rng)
    adam = Steps(len(net.w), RATE)
    for _ in range(1000):
        some = rng.integers(0, LEARN, ROWS)
        seen = net.through(x[some])
        net.w = net.w + adam.step(net.slopes(seen, lesson(seen[-1], ANSWERS[y[some]], 1)))
    return net


@lru_cache(maxsize=64)
def student(way, neurons, count, steps, hidden, seed, heat):
    """The weights after every shown step. `hidden` is a digit it never gets to see."""
    x, y, *_ = data()
    # The first pictures are those that somebody has named. For the last method the others are there too.
    named = np.flatnonzero(y[:count] != hidden)
    all_of_them = np.flatnonzero(y != hidden) if way == "more" else named
    said = the_teacher(seed)(x)
    rng = np.random.default_rng([seed, 72])
    net = Flat((SIDE**2, neurons, 10), rng)
    adam, out, keep = Steps(len(net.w), RATE), [], shown(steps, 40)
    for step in range(steps + 1):
        if step in keep:
            out.append((step, net.w))
        if step == steps:
            break
        some = all_of_them[rng.integers(0, len(all_of_them), ROWS)]
        seen = net.through(x[some])
        if way == "names":
            pull = lesson(seen[-1], ANSWERS[y[some]], 1)
        elif way == "numbers":
            # Both without their mean, since softmax does not notice it.
            pull = seen[-1] - said[some]
            pull = (pull - pull.mean(axis=1, keepdims=True)) / 10 / ROWS
        else:
            pull = lesson(seen[-1], chances(said[some] / heat), heat)
        net.w = net.w + adam.step(net.slopes(seen, pull))
    return net, out


BOX = (0, 0, 16, 9)


def _bars(parts, left, bottom, tall, paint, gap=0.98):
    layers = []
    for k, part in enumerate(parts):
        box = [left + gap * k, bottom, left + gap * k + 0.7 * gap, bottom + tall * max(part, 0.006)]
        value, tint, alpha = paint(k)
        layers.append(cells([[value]], box, tint=tint, alpha=alpha))
    return layers


def _frames(way):
    def run(s):
        heat = getattr(s, "heat", 1.0)
        hidden = -1 if s.hide == "none" else NAMES.index(s.hide)
        lift = s.lift if hidden >= 0 else 0.0
        teacher = the_teacher(s.seed)
        *_, x, y = data()
        one = s.which % len(x)
        net, steps = student(way, s.neurons, s.count, s.steps, hidden, s.seed, heat)
        other = None
        if way != "names":
            other = student("names", s.neurons, s.count, s.steps, hidden, s.seed, 1.0)
        master = teacher(x)
        great = float((master.argmax(axis=1) == y).mean())
        view = heat if way in ("answers", "more") else 1.0
        its = chances(master[[one]] / view)[0]
        first, gap = 5.6, 0.98
        paper = [
            cells(x[one].reshape(SIDE, SIDE), [0.4, 4.7, 3.9, 8.2], gray=True),
            words([(2.15, 4.35)], [f"test digit: {y[one]}"], color="soft", size=12),
            words([(4.75, 7.45), (4.75, 5.35), (4.4, 1.55)], ["teacher", "student", "right"], color="ink", size=12),
            *_bars(its, first, 6.75, 1.6, lambda k: (1, "soft", 0.75)),
            words([(first + gap * k + 0.34, 6.5) for k in range(10)], [str(k) for k in range(10)], color="soft", size=12),
            lines([[(0.4, 3.75), (15.6, 3.75)]], "soft", width=1, alpha=0.3),
            words([(first + gap * k + 0.34, 0.75) for k in range(10)], [str(k) for k in range(10)], color=["bad" if k == hidden else "soft" for k in range(10)], size=12),
            words([(10.2, 0.3)], ["accuracy per class" if hidden < 0 else f"accuracy per class (never seen: {hidden})"], color="soft", size=12),
        ]  # fmt: skip
        for n, (step, w) in enumerate(steps):
            said = net(x, w)
            if hidden >= 0:
                said = said + lift * ANSWERS[hidden]
            told = said.argmax(axis=1)
            good = float((told == y).mean())
            each = [float((told[y == k] == k).mean()) for k in range(10)]
            own = chances(said[[one]] / view)[0]
            guess = int(own.argmax())
            beside = None
            if other is not None:
                beside = float((other[0](x, other[1][n][1]).argmax(axis=1) == y).mean())
            layers = [
                *paper,
                *_bars(own, first, 4.45, 1.6, lambda k, g=guess: (1, "bad", 1) if k == g and g != y[one] else (1, None, 1)),
                *_bars(each, first, 1.0, 2.35, lambda k: (1, "bad", 1) if k == hidden else (1, None, 0.75)),
                lines([[(first, 1.0 + 2.35 * v), (first + 9.7, 1.0 + 2.35 * v)] for v in (0.5, 1)], "soft", width=1, alpha=0.3),
            ]  # fmt: skip
            seen_kind = each[hidden] if hidden >= 0 else None
            marks = {"this method": 100 * good}
            if beside is not None:
                marks["labels only"] = 100 * beside
            yield Frame(
                step,
                _say(way, step == s.steps, good, beside, seen_kind, hidden),
                layers,
                [
                    (percent(good), "test accuracy"),
                    (percent(seen_kind), f"accuracy on the digit {hidden}, never seen in training")
                    if seen_kind is not None
                    else (percent(great), "accuracy of the teacher"),
                ],
                {"test accuracy, in %": marks},
                {
                    "Weights of the student": str(len(w)),
                    "Weights of the teacher": str(len(teacher.w)),
                    "Training images": str(
                        int((data()[1][: LEARN if way == "more" else s.count] != hidden).sum())
                    ),
                },
                BOX,
                _matched(way, said[one], master[one], int(y[one]), heat, good, len(y)),
            )

    return run


def _matched(way, said, master, right, heat, good, many):
    """The student and the teacher on the shown digit, and the loss of the method for it."""
    heat = heat if way in ("answers", "more") else 1.0
    own = chances(said[None] / heat)[0]
    parts, k = np.exp(said / heat), int(own.argmax())
    rows = [
        line(f"exp(z_{i}/T)", part, **{f"z_{i}": z, "T": heat})
        if heat != 1
        else line(f"exp(z_{i})", part, **{f"z_{i}": z})
        for i, (z, part) in enumerate(zip(said, parts, strict=True))
    ]
    whole, softer = parts.sum(), f" at temperature {heat:g}" if heat != 1 else ""
    text = f"P_{k} = exp(z_{k}/T)/S" if heat != 1 else f"P_{k} = exp(z_{k})/S"
    names = {f"z_{k}": said[k], "S": whole} | ({"T": heat} if heat != 1 else {})
    found = [
        equation(f"Softmax of the student for the shown digit{softer}", rows, total=("S", whole)),
        equation("Its most likely class", line(text, own[k], **names)),
    ]
    if way == "names":
        one = line(
            f"L = -log(p_{right})",
            -np.log(max(own[right], 1e-300)),
            **{f"p_{right}": max(own[right], 1e-300)},
        )
        found.append(equation(f"Cross-entropy with the label {right}", one))
    elif way == "numbers":
        a, b = said - said.mean(), master - master.mean()
        rows = [
            line(f"(a_{i} - b_{i})^2/20", (u - v) ** 2 / 20, **{f"a_{i}": u, f"b_{i}": v})
            for i, (u, v) in enumerate(zip(a, b, strict=True))
        ]
        lead = "Squared differences to the teacher's logits, both without their mean"
        found.append(equation(lead, rows, total=("L", ((a - b) ** 2).sum() / 20)))
    else:
        wanted = chances(master[None] / heat)[0]
        each = -wanted * np.log(np.maximum(own, 1e-300))
        rows = [
            line(f"-q_{i}*log(p_{i})", one, **{f"q_{i}": q, f"p_{i}": max(p, 1e-300)})
            for i, (q, p, one) in enumerate(zip(wanted, own, each, strict=True))
        ]
        lead = "Cross-entropy between the teacher's probabilities q and the student's p"
        found.append(equation(lead, rows, total=("H", each.sum())))
        one = line("L = T^2*H", heat**2 * each.sum(), T=heat, H=each.sum())
        found.append(equation("Loss, scaled so that its gradient does not shrink with T", one))
    return [*found, share(round(good * many), many, "Test accuracy")]


def _say(way, over, good, beside, seen_kind, hidden):
    if not over:
        return (
            "The student is trained on hard labels only."
            if way == "names"
            else "The student is trained on the teacher’s full output distribution, including the probabilities of the wrong classes."
        )
    if seen_kind is not None:
        if seen_kind > 0.3:
            return f"It has never seen a {hidden} and still recognizes many. All it knows about them comes from the probabilities the teacher gives to {hidden} on other digits."
        return f"It has never seen a {hidden} and does not recognize them."
    if beside is None:
        return "The baseline: training on labels only."
    if good > beside + 0.01:
        return "The soft targets contain more information than a label, for example that this 7 looks a little like a 1."
    if good < beside - 0.01:
        return "Training on labels alone would have been better here. The student is too small, or it has enough data of its own."
    return "No difference here between soft targets and labels."  # fmt: skip


HEAT = Dial("heat", "Temperature T", 8, 1, 30)

TEACHER = Lab(
    "Knowledge distillation",
    "A large network (teacher) is trained to classify digits, and a small one (student) learns from its outputs. Top: class probabilities of the teacher. Middle: those of the student. Bottom: test accuracy of the student per class.",
    {
        "answers": Method(
            "Soft targets",
            "The student matches the teacher’s output distribution. A higher temperature makes the small probabilities larger, so that they contribute to the loss (Hinton distillation).",
            _frames("answers"),
            (HEAT,),
        ),
        "numbers": Method(
            "Logit matching",
            "The student matches the ten logits, the outputs before the softmax. This is the limit of a very high temperature.",
            _frames("numbers"),
        ),
        "more": Method(
            "Distillation on unlabelled images",
            "The teacher can also label images that nobody has labelled. The student is trained on all 1300.",
            _frames("more"),
            (HEAT,),
        ),
        "names": Method(
            "Labels only",
            "No teacher. Ordinary training on hard labels.",
            _frames("names"),
        ),
    },
    (
        Dial("neurons", "Neurons of the student", 10, 2, 32, whole=True),
        Dial("count", "Labelled images", 60, 20, LEARN, whole=True),
        Choice("hide", "Class hidden from the student", {"none": "none", **{name: str(k) for k, name in enumerate(NAMES)}}),
        Dial("lift", "Bias correction for the hidden class", 0, 0, 10),
        Dial("which", "Test digit shown", 0, 0, 496, whole=True),
        Dial("steps", "Training steps", 500, 20, 1000, whole=True),
        Dial("seed", "Seed", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "Soft targets against labels",
            "The student gets only 60 images. With labels its test accuracy is 81 %, with soft targets 87 % (median of 12 students). The teacher’s output also says which other digits the image resembles.",
            "answers",
        ),
        Example(
            "Recognizing a class it never saw",
            "The student never saw a 3 in training and recognizes 81 % of them. The information comes from the probability of “3” that the teacher assigns to 8s, 2s and 5s. With labels only it recognizes none. The high temperature matters: at T = 3 it recognizes none either.",
            "answers",
            {"count": 1300, "hide": "three", "heat": 20, "which": 29},
        ),
        Example(
            "Correcting the class bias",
            "The student was never trained with 3 as the correct class, so its bias for this class is too low. Adding 3 to that logit raises the accuracy on 3s to 94 %.",
            "answers",
            {"count": 1300, "hide": "three", "heat": 20, "lift": 3, "which": 29},
        ),
        Example(
            "Unlabelled images",
            "Sixty images are labelled, and the teacher provides targets for all 1300. The student reaches 96 %. The teacher itself was trained on the full set of labels, so the labelling effort is hidden there.",
            "more",
        ),
        Example(
            "Enough labelled data",
            "With all 1300 labelled images, training on labels is slightly better, 97 % against 96 %. Distillation helps most when data is scarce.",
            "answers",
            {"count": 1300},
        ),
    ),
    rules=False,
)  # fmt: skip
