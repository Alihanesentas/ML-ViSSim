"""The same networks with and without physics, and what each of them gets wrong where."""

import numpy as np

from core.errors import InvalidInput
from services.equations.reference import NoReference
from services.physics.loss import Loss
from services.physics.measuring import Measured, errors, simple
from services.physics.plan import Plan
from services.physics.training import train

# How strongly large weights may be punished in a network without physics. It chooses by itself.
SMALL = (0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
PARTS = 5
FRAMES = 48
METHODS = {
    "plain": "Measurements only",
    "regular": "Measurements only, kept smooth",
    "conditions": "Measurements, start and edges",
    "physics": "Measurements and equations",
    "only": "Equations only",
}
# The kinds of terms that a method learns from.
LEARNS = {
    "plain": {"measured"},
    "regular": {"measured"},
    "conditions": {"measured", "condition"},
    "physics": {"measured", "condition", "law"},
    "only": {"condition", "law"},
}


def weights_of(plan: Plan, method: str, factor: float = 1.0) -> np.ndarray:
    """What every term counts in one method. Those that do not belong to it count nothing."""
    return np.array(
        [
            one.weight * (kind in LEARNS[method]) * (1.0 if kind == "measured" else factor)
            for one, kind in zip(plan.terms, plan.kinds(), strict=True)
        ]
    )


def methods_of(plan: Plan) -> list[str]:
    """Those that differ from each other with these terms."""
    there, found = {*plan.kinds()}, {}
    for name, kinds in LEARNS.items():
        if kinds & there and (name != "regular" or "measured" in there):
            found.setdefault((frozenset(kinds & there), name == "regular"), name)
    # Without a law the longest list of terms is still what somebody typed in.
    return [*found.values()]


def best_small(plan: Plan, seen: list[Measured], seeds: list[int]) -> np.ndarray:
    """For every set of measurements the punishment that guesses left-out ones best.

    The measurements are cut into parts. Each part is guessed by a network that has not seen it.
    Nothing that is held back for the judgement is used.
    """
    jobs, cut, rests = [], [], []
    for k, (some, seed) in enumerate(zip(seen, seeds, strict=True)):
        for part in range(PARTS):
            learned, rest = {}, {}
            for name, rows in some.seen.items():
                size = rows["value"].size
                order = np.random.default_rng([seed, 5]).permutation(size)
                out = np.isin(np.arange(size), order[part::PARTS])
                if out.all() or not out.any():
                    out = np.arange(size) == order[part % size]
                learned[name] = {n: v[~out] for n, v in rows.items()}
                rest[name] = {n: v[out] for n, v in rows.items()}
            for much in SMALL:
                jobs.append((k, much))
                cut.append(Measured(learned, some.held))
                rests.append(rest)
    data = _part(plan, "plain")
    start = [seeds[k] for k, _much in jobs]
    loss = data.loss(
        data.rows(cut, start),
        plan.scales(cut),
        np.tile(weights_of(data, "plain"), (len(jobs), 1)),
        np.array([much for _k, much in jobs]),
    )
    own = plan.choices
    done = train(loss, loss.start(start), own.steps, own.algorithm, own.rate)
    off = np.zeros((len(seen), len(SMALL)))
    for i, ((k, much), rest) in enumerate(zip(jobs, rests, strict=True)):
        one, total = loss.take(np.array([i])), 0.0
        for name, rows in rest.items():
            found = one.predict(done.theta[[i]], rows)[0, :, plan.equations.unknowns.index(name)]
            size = plan.scales([seen[k]]).sizes[0, 0, plan.equations.unknowns.index(name)]
            total += (((found - rows["value"]) / size) ** 2).sum()
        off[k, SMALL.index(much)] += total if np.isfinite(total) else np.inf
    return np.array(SMALL)[off.argmin(axis=1)]


def _part(plan: Plan, method: str) -> Plan:
    """The same with those terms alone that a method uses, which saves the others' calculation."""
    kinds = zip(plan.terms, plan.kinds(), strict=True)
    terms = [one for one, kind in kinds if kind in LEARNS[method]]
    if len(terms) == len(plan.terms):
        return plan
    return Plan(plan.own, terms, plan.equations.numbers, (), plan.choices, plan.split)


def frames(steps: int) -> list[int]:
    """Steps to keep: close to each other at the start, where the most happens."""
    return np.unique((steps * np.linspace(0, 1, FRAMES) ** 1.8).round().astype(int)).tolist()


class Judge:
    """How far off somebody is, in every region, from the truth and from measurements held back."""

    def __init__(self, plan: Plan, truth, seen: Measured, shown: str):
        self.places, self.k = plan.everywhere(), plan.equations.unknowns.index(shown)
        self.right = None if truth is None else np.asarray(truth[shown](self.places), float)
        self.regions = plan.split.region(self.places)
        self.held = seen.held.get(shown)
        if self.held is not None and not self.held["value"].size:
            self.held = None
        if self.held is not None:
            self.held_regions = plan.split.region(self.held)
        if self.right is None and self.held is None:
            raise InvalidInput(f"Nothing is known about {shown} to judge the networks by")

    def __call__(self, guess) -> dict:
        """`guess` gives all values at some places, as (networks, places)."""
        found = {}
        if self.right is not None:
            found["truth"] = errors(guess(self.places) - self.right, self.regions)
        if self.held is not None:
            found["held"] = errors(guess(self.held) - self.held["value"], self.held_regions)
        return found


def others(plan: Plan, seen: Measured, judge: Judge, shown: str) -> dict:
    """Two that need no network: lines between the measurements, and the equations alone."""
    found = {}
    if shown in seen.seen and plan.directly(shown):
        rows = seen.seen[shown]
        found["simple"] = judge(lambda places: simple(rows, plan.spans, places)[None])
    try:
        solved = plan.own.solved(plan.equations.numbers)[shown]
        found["solver"] = judge(lambda places: solved(places)[None])
        found["solver"]["values"] = solved(judge.places)
    except NoReference as why:
        found["no_solver"] = str(why)
    return found


def compare(plan: Plan, truth, seen: Measured, shown: str) -> dict:
    """All methods from the same first weights, on the same measurements, with the same steps."""
    own, seed = plan.choices, plan.choices.seed
    methods = methods_of(plan)
    count = len(methods)
    small = np.full(count, own.small)
    if "regular" in methods:
        small[methods.index("regular")] = max(own.small, best_small(plan, [seen], [seed])[0])
    weights = np.stack([weights_of(plan, name) for name in methods])
    loss = plan.loss(plan.rows([seen], [seed]), plan.scales([seen]), weights, small)
    keep, parts, pulls, guesses, off, numbers = frames(own.steps), [], [], [], [], []
    judge = Judge(plan, truth, seen, shown)

    def onstep(step, theta):
        if step not in keep:
            return
        parts.append(loss.parts(theta))
        pulls.append(loss.pulls(theta))
        guesses.append(loss.predict(theta, judge.places)[..., judge.k])
        off.append(judge(lambda places: loss.predict(theta, places)[..., judge.k]))
        numbers.append(loss.numbers(theta))

    start = loss.start([seed] * count)
    done = train(loss, start, own.steps, own.algorithm, own.rate, onstep)
    return {
        "methods": methods,
        "frames": keep,
        "weights": weights,
        "small": small,
        "parts": np.array(parts),
        "pulls": np.array(pulls),
        "guesses": np.array(guesses),
        "off": off,
        "numbers": np.array(numbers),
        "stuck": done.stuck,
        "loss": loss,
        "judge": judge,
        "others": others(plan, seen, judge, shown),
        "count": loss.count,
        "start": start,
    }


def _guess(loss: Loss, theta, k: int):
    return lambda places: loss.predict(theta, places)[..., k]


def experiment(plan: Plan, truth, seen: list[Measured], seeds, shown: str, only=(), factor=1.0):
    """The errors of every method for several sets of measurements, one network for each."""
    own, found = plan.choices, {}
    judges = [Judge(plan, truth, one, shown) for one in seen]
    scales = plan.scales(seen)
    for method in only or methods_of(plan):
        some = _part(plan, method)
        small = np.full(len(seeds), own.small)
        if method == "regular":
            small = np.maximum(small, best_small(plan, seen, seeds))
        weights = np.tile(weights_of(some, method, factor), (len(seeds), 1))
        loss = some.loss(some.rows(seen, seeds), scales, weights, small)
        done = train(loss, loss.start(seeds), own.steps, own.algorithm, own.rate)
        found[method] = {
            "off": [
                judge(_guess(loss.take(np.array([i])), done.theta[[i]], judge.k))
                for i, judge in enumerate(judges)
            ],
            "small": small,
            "numbers": loss.numbers(done.theta),
        }
    if not only:
        each = [others(plan, one, judge, shown) for one, judge in zip(seen, judges, strict=True)]
        for name in ("simple", "solver"):
            if all(name in one for one in each):
                found[name] = {"off": [one[name] for one in each]}
    return found
