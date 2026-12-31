"""Looking for the new: robots in a maze, and what happens if evolution stops asking who is nearest to
the goal."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from core.told import equation, largest, line, note
from labs.front import ranks, room
from labs.lab import (
    Choice,
    Dial,
    Example,
    Frame,
    Lab,
    Method,
    cells,
    curve,
    dots,
    lines,
    shown,
    words,
)

OTHERS = 5  # so many other seeds show whether it is chance
NEAR = 15  # so many neighbours say how new a place is, as in the paper
FIELDS = 16  # the map is so many fields wide and high
STEPS = 80
HIDDEN = 4
SEES = 1.0  # so far a robot sees
GRID, LOOKS = 128, 128
EYES = np.radians([-90, -45, 0, 45, 90])
INPUTS = len(EYES) + 3  # what the eyes say, the direction of the goal, and a one
SIZE = HIDDEN * INPUTS + 2 * (HIDDEN + 1)
REACHED = 0.05  # so near to the goal counts as there
BOX = [(0, 0, 1, 0), (1, 0, 1, 1), (0, 1, 1, 1), (0, 0, 0, 1)]
# Every wall runs along the picture or up in it: from x, y to x, y.
MAZES = {
    "bowl": (
        "U-shaped trap",
        (0.5, 0.35),
        (0.5, 0.9),
        [(0.14, 0.7, 0.86, 0.7), (0.14, 0.2, 0.14, 0.7), (0.86, 0.2, 0.86, 0.7), (0.14, 0.2, 0.4, 0.2), (0.6, 0.2, 0.86, 0.2)],
    ),
    "corners": (
        "winding corridors",
        (0.1, 0.1),
        (0.1, 0.9),
        [(0, 0.62, 0.85, 0.62), (0.2, 0.32, 1, 0.32), (0.55, 0.8, 0.55, 1), (0.3, 0.62, 0.3, 0.84), (0.5, 0.45, 0.5, 0.62)],
    ),
    "open": ("open, two posts", (0.1, 0.1), (0.88, 0.9), [(0.4, 0.2, 0.4, 0.5), (0.65, 0.5, 0.65, 0.8)]),
}  # fmt: skip


def free_way(at, angle, walls):
    """How far it is to the next wall from every place, in each of its directions."""
    dx, dy = np.cos(angle), np.sin(angle)
    way, along = np.full(angle.shape, 9.0), walls[:, 1] == walls[:, 3]
    # Walls along the picture first, and then those up in it with x and y exchanged.
    for these, (a, b), (da, db) in (
        (walls[along], at.T, (dx, dy)),
        (walls[~along][:, [1, 0, 3, 2]], at.T[::-1], (dy, dx)),
    ):
        low, level, high, _ = these.T[..., None, None]
        # So small a number instead of 0 that the wall is out of reach.
        far = (level - b[:, None]) / np.where(np.abs(db) < 1e-9, 1e-9, db)
        cut = a[:, None] + far * da
        miss = (far < 0) | (cut < low - 1e-6) | (cut > high + 1e-6)
        np.minimum(way, np.where(miss, 9, far).min(axis=0), out=way)
    return way


@lru_cache(maxsize=len(MAZES))
def sights(maze):
    """What an eye sees, worked out before: from every place of a fine grid in 128 directions."""
    middle = (np.arange(GRID) + 0.5) / GRID
    at = np.stack(np.meshgrid(middle, middle), axis=-1).reshape(-1, 2)
    look = np.arange(LOOKS) * 2 * np.pi / LOOKS
    far = free_way(at, np.tile(look, (len(at), 1)), np.array(BOX + MAZES[maze][3], dtype=float))
    return np.minimum(far, SEES).astype(np.float32).ravel()


def seen_from(table, at, angle):
    x, y = np.minimum((at * GRID).astype(int), GRID - 1).T
    turn = np.rint(angle * (LOOKS / (2 * np.pi))).astype(int) % LOOKS
    return table[((y * GRID + x) * LOOKS)[:, None] + turn]


def drive(maze, genes):
    """Where all these robots go: their place after every step, (steps + 1, robots, 2)."""
    _name, start, goal, inner = MAZES[maze]
    walls, goal, count = np.array(BOX + inner, dtype=float), np.array(goal), len(genes)
    first = genes[:, : HIDDEN * INPUTS].reshape(count, HIDDEN, INPUTS)
    second = genes[:, HIDDEN * INPUTS :].reshape(count, 2, HIDDEN + 1)
    at, head = np.tile(np.array(start), (count, 1)), np.full(count, np.pi / 2)
    way, on, table = [at], np.ones(count), sights(maze)
    seen, inside = np.ones((count, INPUTS, 1)), np.ones((count, HIDDEN + 1, 1))
    for _ in range(STEPS):
        seen[:, : len(EYES), 0] = seen_from(table, at, head[:, None] + EYES) / SEES
        to, east, north = goal - at, np.cos(head), np.sin(head)
        far = np.sqrt((to**2).sum(axis=1)) + 1e-9
        seen[:, -3, 0] = (to[:, 0] * east + to[:, 1] * north) / far
        seen[:, -2, 0] = (to[:, 1] * east - to[:, 0] * north) / far
        inside[:, :HIDDEN] = np.tanh(first @ seen)
        turn, speed = np.tanh(second @ inside)[..., 0].T
        head = head + 0.8 * turn * on
        # It stops a little before the wall.
        ahead = free_way(at, head[:, None], walls)[:, 0]
        step = np.minimum(0.022 * (1 + speed) * on, np.maximum(ahead - 0.012, 0))
        at = at + step[:, None] * np.column_stack([np.cos(head), np.sin(head)])
        on = on * (((at - goal) ** 2).sum(axis=1) >= REACHED**2)
        way.append(at)
    return np.array(way)


@dataclass
class Seen:
    """What became of a group: where they ended, how far that is from the goal, how long the way was."""

    ends: np.ndarray
    far: np.ndarray
    long: np.ndarray


def judged(maze, ways):
    goal = np.array(MAZES[maze][2])
    long = np.linalg.norm(np.diff(ways, axis=0), axis=2).sum(axis=0)
    return Seen(ways[-1], np.linalg.norm(ways[-1] - goal, axis=1), long)


def fresh(ends, known):
    """How new each end is: the mean distance to its nearest neighbours among all known ones."""
    (x, y), (a, b) = ends.T[..., None], known.T
    gap = np.sqrt((x - a) ** 2 + (y - b) ** 2)
    count = min(NEAR + 1, gap.shape[1])
    # The nearest one is itself.
    return np.partition(gap, count - 1, axis=1)[:, :count].sum(axis=1) / max(count - 1, 1)


def field(ends):
    x, y = np.clip((ends * FIELDS).astype(int), 0, FIELDS - 1).T
    return y * FIELDS + x


# ---- the methods. Each one yields a group of genes and is sent what became of it.


def _start(rng, count):
    return rng.normal(0, 1, (count, SIZE))


def _children(rng, group, s, points):
    """The better one of two is the parent, and every number changes a little."""
    pairs = rng.integers(len(group), size=(s.members, 2))
    one, other = pairs.T
    chosen = np.where(points[one] >= points[other], one, other)
    return _changed(rng, group[chosen], s)


def _changed(rng, parents, s):
    return parents + rng.normal(0, s.jump, parents.shape) * (rng.random(parents.shape) < 0.3)


def _join(a, b):
    return Seen(*(np.concatenate([x, y]) for x, y in zip(vars(a).values(), vars(b).values(), strict=True)))  # fmt: skip


def _pick(seen, keep):
    return Seen(*(x[keep] for x in vars(seen).values()))


def _bred(score):
    """Parents and children together, and the better half stays. `score` says what better means."""

    def run(rng, s):
        group = _start(rng, s.members)
        seen = yield group, None
        store = seen.ends[: s.kept]
        while True:
            points = score(seen, np.concatenate([seen.ends, store]), s)
            born = _children(rng, group, s, points)
            new = yield born, store
            store = np.concatenate([store, new.ends[rng.permutation(len(born))[: s.kept]]])
            group, seen = np.concatenate([group, born]), _join(seen, new)
            points = score(seen, np.concatenate([seen.ends, store]), s)
            keep = np.argsort(-points, kind="stable")[: s.members]
            group, seen = group[keep], _pick(seen, keep)

    return run


def by_goal(seen, _known, _s):
    return -seen.far


def by_newness(seen, known, _s):
    return fresh(seen.ends, known)


def by_both(seen, known, s):
    """Both of them on the same scale from 0 to 1."""

    def even(x):
        return (x - x.min()) / max(np.ptp(x), 1e-9)

    return s.new * even(fresh(seen.ends, known)) + (1 - s.new) * even(-seen.far)


def by_neighbours(seen, known, _s):
    """New, and better than those that end nearby: two goals, sorted as in NSGA-II."""
    gap = np.linalg.norm(seen.ends[:, None] - seen.ends[None], axis=2)
    near = np.argsort(gap, axis=1, kind="stable")[:, 1 : NEAR + 1]
    beaten = (seen.long[near] > seen.long[:, None] + 1e-9).sum(axis=1)
    goals = np.column_stack([-fresh(seen.ends, known), -beaten])
    rank = ranks(goals)
    crowd = np.zeros(len(goals))
    for k in range(rank.max() + 1):
        crowd[rank == k] = room(goals[rank == k])
    order = np.lexsort((-crowd, rank))
    points = np.empty(len(goals))
    points[order] = -np.arange(len(goals))
    return points


def elites(rng, s):
    """MAP-Elites: in every field of the map the one with the shortest way there stays."""
    best, long, ends = {}, np.full(FIELDS**2, np.inf), {}
    group = _start(rng, s.members)
    while True:
        seen = yield group, np.array(list(ends.values())) if ends else None
        for k, where in enumerate(field(seen.ends).tolist()):
            if seen.long[k] < long[where]:
                best[where], long[where], ends[where] = group[k], seen.long[k], seen.ends[k]
        have = list(best)
        group = _changed(rng, np.array([best[have[k]] for k in rng.integers(len(have), size=s.members)]), s)  # fmt: skip


def chance(rng, s):
    while True:
        yield _start(rng, s.members), None


WAYS = {
    "goal": _bred(by_goal),
    "new": _bred(by_newness),
    "both": _bred(by_both),
    "local": _bred(by_neighbours),
    "elites": elites,
    "chance": chance,
}


class Search:
    """One run: which fields were reached, and after how many tries somebody was at the goal."""

    def __init__(self, way, s, seed):
        self.course = WAYS[way](np.random.default_rng([seed, 21]), s)
        self.group, self.store = next(self.course)
        self.tries, self.found, self.fields, self.near = 0, None, set(), np.inf

    def told(self, seen):
        there = np.flatnonzero(seen.far < REACHED)
        if self.found is None and len(there):
            self.found = self.tries + int(there[0]) + 1
        self.tries += len(self.group)
        self.fields |= set(field(seen.ends).tolist())
        self.near = min(self.near, float(seen.far.min()))
        self.group, self.store = self.course.send(seen)


def searches(way, s, seeds):
    """Several searches side by side. All robots of a round drive at once, which is much faster."""
    all_ = [Search(way, s, seed) for seed in seeds]
    while True:
        ways = drive(s.maze, np.concatenate([one.group for one in all_]))
        parts = [ways[:, k * s.members : (k + 1) * s.members] for k in range(len(all_))]
        seen = [judged(s.maze, part) for part in parts]
        store = all_[0].store
        for one, what in zip(all_, seen, strict=True):
            one.told(what)
        yield all_, parts[0], seen[0], store


def ends(way, s):
    """How many of the other seeds get to the goal, after how many tries, and how many fields they see."""
    return _summed(
        next(all_ for all_, *_ in searches(way, s, _others(s)) if all_[0].tries >= s.tries)
    )


def _others(s):
    return [1000 + s.seed + k for k in range(OTHERS)]


def _summed(all_):
    found = [one.found for one in all_]
    tries = sorted(x if x is not None else np.inf for x in found)[len(all_) // 2]
    fields = float(np.median([len(one.fields) for one in all_]))
    return sum(x is not None for x in found), None if np.isinf(tries) else int(tries), int(fields)


def _frames(way, s):
    # The other seeds drive along, only to be counted at the end.
    history, picture = [], searches(way, s, [s.seed, *_others(s)])
    counts = np.zeros(FIELDS**2)
    best, near = None, np.inf
    for all_, ways, seen, store in picture:
        one = all_[0]
        counts += np.bincount(field(seen.ends), minlength=FIELDS**2)
        k = int(np.argmin(seen.far))
        if seen.far[k] < max(near, REACHED) and (best is None or near >= REACHED or seen.long[k] < best[1]):  # fmt: skip
            best, near = (ways[:, k], float(seen.long[k])), min(near, float(seen.far[k]))
        mean = float(np.median(seen.far))
        math = _told(way, s, k, ways, seen, store)
        history.append(
            (ways, seen, store, counts.copy(), best, near, one.found, one.tries, mean, math)
        )
        if one.tries >= s.tries:
            break
    if len(history) == 1:
        history *= 2
    there, tries, fields = _summed(all_[1:])
    last, wanted = len(history) - 1, shown(len(history) - 1, 80)
    _name, start, goal, inner = MAZES[s.maze]
    walls = lines([[(a, b), (c, d)] for a, b, c, d in BOX + inner], "ink", width=3)
    marks = [
        dots([goal], 2, size=2.6),
        dots([start], "soft", size=2),
        words([(goal[0] + 0.05, goal[1])], ["goal"], color=2, size=13),
        words([(start[0] + 0.03, start[1] - 0.035)], ["start"], color="soft", size=12),
    ]
    for k, (ways, seen, store, counted, best, near, found, tried, mean, math) in enumerate(history):
        if k not in wanted:
            continue
        reached = int(np.count_nonzero(counted))
        shade = np.where(counted > 0, 0.25 + 0.5 * np.log1p(counted) / np.log1p(200), 0)
        yield Frame(
            k,
            _say(found, near, reached) if k == last else SAYS[way],
            [
                cells(shade.reshape(FIELDS, FIELDS)[::-1].round(2), (0, 0, 1, 1), alpha=0.4),
                walls,
                *([dots(store, "soft", size=0.6, alpha=0.6)] if store is not None and len(store) else []),
                lines(np.swapaxes(ways[::4], 0, 1)[:24], 0, width=1, alpha=0.4),
                curve(*best[0][::2].T, 2 if near < REACHED else 1, width=2.6),
                dots(seen.ends, 3, size=1.1),
                *marks,
            ],
            [
                (f"{reached} of {FIELDS**2}", "cells reached"),
                (str(tried), f"evaluations, iteration {k + 1}"),
            ],
            {
                "smallest distance to the goal so far": near,
                "median distance, this iteration": mean,
            },
            {
                "Goal reached": f"after {found} evaluations" if found else "not yet",
                f"With {OTHERS} other seeds": f"{there} reach the goal",
                "Evaluations needed, median": str(tries) if tries else f"more than {s.tries}",
                "Cells reached, median": f"{fields} of {FIELDS**2}",
            },
            (0, 0, 1, 1),
            math,
        )  # fmt: skip


def _told(way, s, k, ways, seen, store):
    """What the robot k, the nearest to the goal, is worth to the method."""
    (x, y), (a, b) = seen.ends[k], MAZES[s.maze][2]
    names = {"x": x, "g_x": a, "y": y, "g_y": b}
    far = line("d = sqrt((x - g_x)^2 + (y - g_y)^2)", seen.far[k], **names)
    found = [equation("Distance of the best robot to the goal", far)]
    if way == "goal":
        found.append(equation("Its fitness", line("F = -d", -seen.far[k], d=seen.far[k])))
    if way == "elites":
        steps = np.diff(ways[:, k], axis=0)
        rows = [
            line(f"sqrt(u_{i}^2 + v_{i}^2)", np.hypot(u, v), **{f"u_{i}": u, f"v_{i}": v})
            for i, (u, v) in enumerate(steps, 1)
        ]
        lead = "Length of its path, step by step. The shortest path to a cell stays"
        found.append(equation(lead, largest(rows, 6, seen.long[k]), total=("L", seen.long[k])))
    if way not in ("new", "both", "local"):
        return found
    known = seen.ends if store is None else np.concatenate([seen.ends, store])
    new, gap = fresh(seen.ends, known), np.sort(np.linalg.norm(known - seen.ends[k], axis=1))
    count = min(NEAR + 1, len(known))
    rows = [
        line(f"d_{i}/n", d / (count - 1), **{f"d_{i}": d, "n": count - 1})
        for i, d in enumerate(gap[1:count], 1)
    ]
    lead = f"Its novelty: mean distance to the {count - 1} nearest final positions"
    found.append(equation(lead, largest(rows, 6, new[k]), total=("ν", new[k])))
    if way == "both":
        names = {
            "w": s.new,
            "ν": new[k],
            "ν_min": new.min(),
            "ν_max": new.max(),
            "d_min": seen.far.min(),
            "d_max": seen.far.max(),
            "d": seen.far[k],
        }
        text = "F = w*(ν - ν_min)/(ν_max - ν_min) + (1 - w)*(d_max - d)/(d_max - d_min)"
        found.append(
            equation(
                "Its fitness, both parts from 0 to 1",
                line(text, by_both(seen, known, s)[k], **names),
            )
        )
    if way == "local":
        near = np.argsort(np.linalg.norm(seen.ends - seen.ends[k], axis=1), kind="stable")[
            1 : NEAR + 1
        ]
        beaten = (seen.long[near] > seen.long[k] + 1e-9).sum()
        lead = "Its local competition: neighbors with a longer path"
        found.append(equation(lead, note(f"of {len(near)} neighbors", beaten)))
    return found


SAYS = {
    "goal": "The robots that end closest to the goal are selected. Pink dots: final positions in this iteration.",
    "new": "Robots that end far from all previous final positions are selected. Grey dots: the archive of past positions.",
    "both": "The score is a weighted sum of goal distance and novelty.",
    "local": "Two objectives: novelty, and a shorter path than nearby solutions.",
    "elites": "Every cell keeps the robot with the shortest path to it. Parents are drawn from all cells.",
    "chance": "Random weights for every robot, without selection.",
}


def _say(found, near, reached):
    if found:
        return f"Robot {found} was the first to reach the goal. Green: the shortest path so far."
    if reached < 0.5 * FIELDS**2:
        return "The goal was not reached. Most robots end at the same wall, and half of the maze was never visited."
    return "The goal was not reached, although much of the maze was explored."


def _method(way):
    return lambda s: _frames(way, s)


JUMP = Dial("jump", "Mutation size", 0.3, 0.05, 1.0)
KEPT = Dial("kept", "Positions archived per iteration", 5, 0, 20, whole=True)
NEWNESS = Lab(
    "Novelty search",
    "A robot with five distance sensors and a small neural network has to cross a maze. It also senses the direction of the goal. Selecting the robots that end closest to the goal is the obvious objective, but the correct path first leads away from it. The other methods reward behaviour that has not been seen before.",
    {
        "goal": Method("Objective-based search", "An ordinary evolutionary algorithm: fitness is the final distance to the goal.", _method("goal"), (JUMP, KEPT)),
        "new": Method("Novelty search", "Ignores the goal. Fitness is the mean distance to the nearest known final positions (Lehman and Stanley 2011).", _method("new"), (JUMP, KEPT)),
        "both": Method("Weighted sum of novelty and goal", "Both criteria on one scale, added with weights.", _method("both"), (JUMP, KEPT, Dial("new", "Weight of novelty", 0.5, 0.0, 1.0))),
        "local": Method("Novelty search with local competition", "Two objectives: novelty, and a shorter path than solutions that end nearby (Lehman and Stanley 2011).", _method("local"), (JUMP, KEPT)),
        "elites": Method("MAP-Elites", "The maze is divided into cells. Each cell stores the best robot that ends in it, here the one with the shortest path (Mouret and Clune 2015).", _method("elites"), (JUMP,)),
        "chance": Method("Random search", "Robots with random weights.", _method("chance"), ()),
    },
    (
        Choice("maze", "Maze", {name: one[0] for name, one in MAZES.items()}),
        Dial("tries", "Evaluation budget", 5000, 200, 8000, whole=True),
        Dial("members", "Robots per iteration", 50, 10, 100, whole=True),
        Dial("seed", "Seed", 1, 0, 99, whole=True),
    ),
    (
        Example("A deceptive objective", "The robots that end closest to the goal are selected. The goal is behind a wall, and all of them gather in front of it. Moving away from the wall would first lower the fitness, so the search is stuck.", "goal", {"maze": "corners"}),
        Example("Novelty instead of the objective", "The goal is ignored. Robots that end in new places are selected, and the population fills the maze cell by cell. All 5 other seeds reach the goal without searching for it.", "new", {"maze": "corners"}),
        Example("Starting inside the trap", "The start is inside a U-shaped wall with the goal right behind it. The solution has to leave through the open side first.", "new", {"maze": "bowl"}),
        Example("Half novelty, half goal", "Equal weights for both criteria. This is not the best choice on every maze. Change the weight to compare.", "both", {"maze": "corners"}),
        Example("MAP-Elites archive", "Every cell stores the robot with the shortest path to it. The result is a whole collection of solutions instead of a single one.", "elites", {"maze": "bowl"}),
        Example("No deception", "Here the goal distance is a good guide, and even random search finds the goal after a few robots.", "goal", {"maze": "open"}),
    ),
    equal=False,
)  # fmt: skip
