"""A small network learns from what a large one says, and not only from the right answers."""

from functools import lru_cache

import numpy as np

from labs.digits import SIDE, pictures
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
            words([(2.15, 4.35)], [f"a new {y[one]}"], color="soft", size=12),
            words([(4.75, 7.45), (4.75, 5.35), (4.4, 1.55)], ["teacher", "student", "right"], color="ink", size=12),
            *_bars(its, first, 6.75, 1.6, lambda k: (1, "soft", 0.75)),
            words([(first + gap * k + 0.34, 6.5) for k in range(10)], [str(k) for k in range(10)], color="soft", size=12),
            lines([[(0.4, 3.75), (15.6, 3.75)]], "soft", width=1, alpha=0.3),
            words([(first + gap * k + 0.34, 0.75) for k in range(10)], [str(k) for k in range(10)], color=["bad" if k == hidden else "soft" for k in range(10)], size=12),
            words([(10.2, 0.3)], ["right, for each kind" if hidden < 0 else f"right, for each kind (never seen: {hidden})"], color="soft", size=12),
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
            marks = {"this way": 100 * good}
            if beside is not None:
                marks["names only"] = 100 * beside
            yield Frame(
                step,
                _say(way, step == s.steps, good, beside, seen_kind, hidden),
                layers,
                [
                    (percent(good), "of new digits are right"),
                    (percent(seen_kind), f"of the {hidden}s, which it has never seen")
                    if seen_kind is not None
                    else (percent(great), "is what the teacher gets"),
                ],
                {"new digits right in %": marks},
                {
                    "Weights of the student": str(len(w)),
                    "Weights of the teacher": str(len(teacher.w)),
                    "Pictures it learns from": str(
                        int((data()[1][: LEARN if way == "more" else s.count] != hidden).sum())
                    ),
                },
                BOX,
            )

    return run


def _say(way, over, good, beside, seen_kind, hidden):
    if not over:
        return (
            "The student only hears which digit it is."
            if way == "names"
            else "The student hears how sure the teacher is of every answer, also of the wrong ones."
        )
    if seen_kind is not None:
        if seen_kind > 0.3:
            return f"It has never seen a {hidden}, and reads many of them. All it knows about them is how much other digits look like one to the teacher."
        return f"It has never seen a {hidden}, and it does not read them."
    if beside is None:
        return "This is what the names alone are good for."
    if good > beside + 0.01:
        return "The teacher's doubts say more than a name: this seven looks a little like a one, that one does not."
    if good < beside - 0.01:
        return "Here the names alone would have been better. The student is too small, or has seen enough by itself."
    return "Here it makes no difference whether it hears the teacher or only the names."  # fmt: skip


HEAT = Dial("heat", "Heat: how soft the teacher's answers are made", 8, 1, 30)

TEACHER = Lab(
    "Teacher and student",
    "A large network has learned to read digits. A small one learns from what it says. Above is how sure the teacher is of each answer, below it the student, and at the bottom how many new digits of each kind the student reads right.",
    {
        "answers": Method(
            "The teacher's answers",
            "The student shall be as sure of every answer as the teacher is. Heat makes the small doubts larger, so that they count (distillation).",
            _frames("answers"),
            (HEAT,),
        ),
        "numbers": Method(
            "The teacher's numbers",
            "The student shall say the same ten numbers, before they are turned into chances. This is what very great heat comes to.",
            _frames("numbers"),
        ),
        "more": Method(
            "Pictures without a name",
            "The teacher can also say something about pictures that nobody has named. The student learns from all 1300.",
            _frames("more"),
            (HEAT,),
        ),
        "names": Method(
            "Only the names",
            "No teacher. The student gets to know which digit it is, and nothing more.",
            _frames("names"),
        ),
    },
    (
        Dial("neurons", "Neurons of the student", 10, 2, 32, whole=True),
        Dial("count", "Pictures with a name", 60, 20, LEARN, whole=True),
        Choice("hide", "A digit the student never sees", {"none": "None", **{name: str(k) for k, name in enumerate(NAMES)}}),
        Dial("lift", "Help for the hidden digit: add to its number", 0, 0, 10),
        Dial("which", "Which new digit to look at", 0, 0, 496, whole=True),
        Dial("steps", "Steps", 500, 20, 1000, whole=True),
        Dial("seed", "Seed", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "More than a name",
            "The student gets only 60 pictures. With their names 81 % of new digits are right, with the teacher's answers 87 % (middle of 12 students). The teacher says not only that this is a 5, but also what else it might nearly be.",
            "answers",
        ),
        Example(
            "It has never seen a three",
            "No three was ever shown to this student, and it reads 81 % of them. What it knows about threes it has from how much the eights, twos and fives looked like one to the teacher. From names alone it reads none. The great heat is needed: at 3 it reads none either.",
            "answers",
            {"count": 1300, "hide": "three", "heat": 20, "which": 29},
        ),
        Example(
            "It only does not dare",
            "It has never been told that a three is the right answer, so it says so too seldom. Add 3 to its number for the three, and it reads 94 % of them. The knowledge was there.",
            "answers",
            {"count": 1300, "hide": "three", "heat": 20, "lift": 3, "which": 29},
        ),
        Example(
            "Pictures that nobody has named",
            "Sixty pictures have a name, and the teacher says something about all 1300. That brings the student to 96 %. The teacher itself has once learned with all the names, so somebody did have to do that work.",
            "more",
        ),
        Example(
            "Nothing left to teach",
            "The student has seen all 1300 pictures with their names. Now the names alone are a little better, 97 % against 96 %. A teacher helps most where there is little to learn from.",
            "answers",
            {"count": 1300},
        ),
    ),
    rules=False,
)  # fmt: skip
