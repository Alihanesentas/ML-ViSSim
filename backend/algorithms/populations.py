"""Algorithms that never ask for the slope: groups of points, chance, and a map of guesses."""

import math

import numpy as np

from algorithms.base_algorithm import BLIND, SEED, BaseAlgorithm, Hyperparameter
from core.told import equation, line, note, terms

TRIAL_JUMPS = 20
REACH = Hyperparameter("reach", "Initial spread", 1.0, 1e-6, 1000)


class Blind(BaseAlgorithm):
    family = BLIND

    def chance(self, iteration: int):
        return np.random.default_rng([self.settings["seed"], iteration])


def costs_at(model, data, places: np.ndarray) -> np.ndarray:
    """The costs of several places, shape (places, weights). One that is no number is the worst."""
    costs = np.asarray(model.costs_at(data, places), dtype=float)
    return np.where(np.isfinite(costs), costs, np.inf)


def _group(memory, name: str, count: int) -> np.ndarray:
    return np.array([memory[f"{name}{k}"] for k in range(count)])


def _keep(memory, name: str, places: np.ndarray) -> None:
    memory.update({f"{name}{k}": np.atleast_1d(place) for k, place in enumerate(places)})


class NelderMead(Blind):
    name = "NelderMead"
    label = "Nelder–Mead"
    formula = "worst corner ← reflected through the others\nexpanded, contracted, or all shrunk"
    description = (
        "A simplex, here a triangle, moves by comparing the cost at its corners. It expands "
        "on open ground and contracts near a minimum. The marker is its best vertex."
    )
    hyperparameters = (REACH,)
    company_shape = "ring"

    def step(self, model, data, current_w, iteration, memory):
        reach = self.settings["reach"]
        if "corner0" in memory:
            corners = _group(memory, "corner", current_w.size + 1)
        else:
            corners = current_w + reach * np.eye(current_w.size + 1, current_w.size, -1)
        costs = costs_at(model, data, corners)
        order = np.argsort(costs, kind="stable")
        corners, costs = corners[order], costs[order]
        middle = corners[:-1].mean(axis=0)

        def at(far):
            place = middle + far * (corners[-1] - middle)
            return place, costs_at(model, data, place[None])[0]

        mirrored, cost = at(-1.0)
        before, worst, center = costs.copy(), corners[-1].copy(), middle.copy()
        done = "reflected"
        if cost < costs[0]:
            further, lower = at(-2.0)
            corners[-1], costs[-1] = (further, lower) if lower < cost else (mirrored, cost)
            done = "expanded" if lower < cost else done
        elif cost < costs[-2]:
            corners[-1], costs[-1] = mirrored, cost
        else:
            nearer, lower = at(-0.5 if cost < costs[-1] else 0.5)
            if lower < min(cost, costs[-1]):
                corners[-1], costs[-1] = nearer, lower
                done = "contracted"
            else:
                done = "all corners shrunk towards the best"
                corners[1:] = (corners[1:] + corners[0]) / 2
                costs[1:] = costs_at(model, data, corners[1:])
        _keep(memory, "corner", corners)
        self.tell(
            lambda: [
                equation(
                    "Cost at the corners of the simplex",
                    *(line(f"f(x_{k + 1})", v) for k, v in enumerate(before)),
                    best="max",
                ),
                equation(
                    "Reflection of the worst corner",
                    line("r_0 = m_0 - (x_0 - m_0)", mirrored[0], m_0=center[0], x_0=worst[0]),
                    line("r_1 = m_1 - (x_1 - m_1)", mirrored[1], m_1=center[1], x_1=worst[1]),
                    note(f"f(r), {done}", cost),
                ),
            ]
        )
        return corners[int(np.argmin(costs))].copy()

    def company(self, memory):
        if "corner0" not in memory:
            return None
        return _group(memory, "corner", memory["corner0"].size + 1)


class SimulatedAnnealing(Blind):
    name = "SimulatedAnnealing"
    label = "Simulated annealing"
    formula = "w ← w + random step\nif the cost is lower, or with probability exp(−Δ / T)"
    description = (
        "A random walk with a falling temperature T. At high T it accepts steps uphill and "
        "can leave local minima, at low T it only goes down."
    )
    hyperparameters = (
        REACH,
        Hyperparameter("heat", "Initial temperature", 0.3, 0, 1e6),
        Hyperparameter("cooling", "Cooling factor per step", 0.98, 0.5, 1),
        SEED,
    )

    def step(self, model, data, current_w, iteration, memory):
        rng, settings = self.chance(iteration), self.settings
        cool = settings["cooling"] ** iteration
        if "usual" not in memory:
            # What a jump from the start usually changes, so that the same heat suits any surface.
            tries = current_w + settings["reach"] * rng.normal(size=(TRIAL_JUMPS, current_w.size))
            changes = np.abs(costs_at(model, data, tries) - model.calculate_cost(data, current_w))
            changes = changes[np.isfinite(changes)]
            memory["usual"] = np.array([changes.mean() if changes.size else 0.0])
        # The jumps get shorter as well, but slower than the heat falls. If both went together, a
        # jump at the end would be as likely to climb as one at the start.
        shorter = max(cool ** (1 / 3), 0.01)
        new_w = current_w + settings["reach"] * shorter * rng.normal(size=current_w.size)
        rise = np.subtract(*costs_at(model, data, np.array([new_w, current_w])))
        heat = settings["heat"] * cool * memory["usual"][0]
        accepted = rise <= 0 or (heat > 0 and rng.random() < math.exp(-rise / heat))
        return new_w if accepted else current_w


class ParticleSwarm(Blind):
    name = "ParticleSwarm"
    label = "Particle swarm"
    formula = "v ← ω · v + pull to own best + pull to global best\nx ← x + v"
    description = (
        "A swarm of particles. Each one keeps its velocity and is pulled towards its own "
        "best position and the best of the swarm, where the marker is drawn."
    )
    hyperparameters = (
        Hyperparameter("birds", "Particles", 12, 2, 40, whole=True),
        Hyperparameter("reach", "Initial spread", 2.0, 1e-6, 1000),
        Hyperparameter("inertia", "Inertia ω", 0.72, 0, 1),
        Hyperparameter("own", "Cognitive weight (own best)", 1.5, 0, 4),
        Hyperparameter("all", "Social weight (global best)", 1.5, 0, 4),
        SEED,
    )
    company_shape = "points"

    def step(self, model, data, current_w, iteration, memory):
        rng, settings, count = self.chance(iteration), self.settings, self.settings["birds"]
        if "bird0" in memory:
            birds, ways, best = (_group(memory, name, count) for name in ("bird", "way", "best"))
        else:
            birds = current_w + settings["reach"] * rng.uniform(-1, 1, (count, current_w.size))
            birds[0] = current_w
            ways, best = (
                0.3 * settings["reach"] * rng.uniform(-1, 1, (count, current_w.size)),
                birds,
            )
        lowest = costs_at(model, data, best)
        leader = best[int(np.argmin(lowest))]
        own, everyone = rng.random((2, count, current_w.size))
        old_way, old = ways[0, 0], birds[0, 0]
        aim = best[0, 0]
        ways = (
            settings["inertia"] * ways
            + settings["own"] * own * (best - birds)
            + settings["all"] * everyone * (leader - birds)
        )
        birds = birds + ways
        costs = costs_at(model, data, birds)
        better = costs < lowest
        best = np.where(better[:, None], birds, best)
        lowest = np.where(better, costs, lowest)
        self.tell(
            lambda: [
                equation(
                    "Velocity of particle 1, w0",
                    line(
                        "ω*v_old",
                        settings["inertia"] * old_way,
                        ω=settings["inertia"],
                        v_old=old_way,
                    ),
                    line(
                        "c_1*r_1*(p - x_old)",
                        settings["own"] * own[0, 0] * (aim - old),
                        c_1=settings["own"],
                        r_1=own[0, 0],
                        p=aim,
                        x_old=old,
                    ),
                    line(
                        "c_2*r_2*(g - x_old)",
                        settings["all"] * everyone[0, 0] * (leader[0] - old),
                        c_2=settings["all"],
                        r_2=everyone[0, 0],
                        g=leader[0],
                        x_old=old,
                    ),
                    total=("v", ways[0, 0]),
                ),
                equation("Position", line("x = x_old + v", birds[0, 0], x_old=old, v=ways[0, 0])),
                equation("Best cost", note("particle 1", lowest[0]), note("swarm", lowest.min())),
            ]
        )
        for name, places in (("bird", birds), ("way", ways), ("best", best)):
            _keep(memory, name, places)
        return best[int(np.argmin(lowest))].copy()

    def company(self, memory):
        return _group(memory, "bird", self.settings["birds"]) if "bird0" in memory else None


class DifferentialEvolution(Blind):
    name = "DifferentialEvolution"
    label = "Differential evolution"
    formula = (
        "trial = a + F · (b − c), with a, b, c from the population\nkeep it if the cost is lower"
    )
    description = (
        "Mutation steps are differences between population members, so their size adapts to "
        "the spread of the population."
    )
    hyperparameters = (
        Hyperparameter("members", "Population size", 12, 4, 40, whole=True),
        Hyperparameter("reach", "Initial spread", 2.0, 1e-6, 1000),
        Hyperparameter("force", "Scale factor F", 0.7, 0, 2),
        Hyperparameter("mix", "Crossover rate CR", 0.9, 0, 1),
        SEED,
    )
    company_shape = "points"

    def step(self, model, data, current_w, iteration, memory):
        rng, settings, count = self.chance(iteration), self.settings, self.settings["members"]
        if "member0" in memory:
            group = _group(memory, "member", count)
        else:
            group = current_w + settings["reach"] * rng.uniform(-1, 1, (count, current_w.size))
            group[0] = current_w
        costs = costs_at(model, data, group)
        # Three others for every point, none of them twice.
        order = rng.random((count, count))
        np.fill_diagonal(order, 2.0)
        a, b, c = (group[k] for k in np.argsort(order, axis=1)[:, :3].T)
        tried = a + settings["force"] * (b - c)
        taken = rng.random((count, current_w.size)) < settings["mix"]
        taken[np.arange(count), rng.integers(current_w.size, size=count)] = True
        tried = np.where(taken, tried, group)
        new = costs_at(model, data, tried)
        better = new <= costs
        k, j = 0, int(taken[0].argmax())
        old, before, crossed = group[k, j], costs[k], tried[k, j]
        self.tell(
            lambda: [
                equation(
                    f"Trial vector of member 1, w{j}",
                    line(
                        "u = a + F*(b - c)",
                        crossed,
                        a=a[k, j],
                        F=settings["force"],
                        b=b[k, j],
                        c=c[k, j],
                    ),
                    line("x", old),
                ),
                equation(
                    "Selection, the lower cost stays",
                    line("f(u)", new[k]),
                    line("f(x)", before),
                    best="min",
                ),
            ]
        )
        group, costs = np.where(better[:, None], tried, group), np.where(better, new, costs)
        _keep(memory, "member", group)
        return group[int(np.argmin(costs))].copy()

    def company(self, memory):
        return _group(memory, "member", self.settings["members"]) if "member0" in memory else None


class GeneticAlgorithm(Blind):
    name = "GeneticAlgorithm"
    label = "Genetic algorithm"
    formula = "parents: tournament of two\nchild = blend of both + mutation"
    description = (
        "Each step is one generation: tournament selection, blend crossover and a small "
        "mutation. The best individual always survives."
    )
    hyperparameters = (
        Hyperparameter("members", "Population size", 20, 4, 40, whole=True),
        Hyperparameter("reach", "Initial spread", 2.0, 1e-6, 1000),
        Hyperparameter("change", "Mutation size", 0.3, 0, 1000),
        Hyperparameter("calm", "Mutation decay per step", 0.98, 0.5, 1),
        SEED,
    )
    company_shape = "points"

    def step(self, model, data, current_w, iteration, memory):
        rng, settings, count = self.chance(iteration), self.settings, self.settings["members"]
        if "member0" in memory:
            group = _group(memory, "member", count)
        else:
            group = current_w + settings["reach"] * rng.uniform(-1, 1, (count, current_w.size))
            group[0] = current_w
        costs = costs_at(model, data, group)
        best = group[int(np.argmin(costs))]
        rivals = rng.integers(count, size=(2, count, 2))
        one, other = rivals[..., 0], rivals[..., 1]
        winners = np.where(costs[one] <= costs[other], one, other)
        share = rng.random((count, current_w.size))
        first, second = group[winners[0]], group[winners[1]]
        group = share * group[winners[0]] + (1 - share) * group[winners[1]]
        size = settings["change"] * settings["calm"] ** iteration
        push = rng.normal(size=(count, current_w.size))
        group = group + size * push
        child, duel = group[1, 0], [costs[k] for k in rivals[0, 1]]
        self.tell(
            lambda: [
                equation(
                    "Tournament for the first parent of child 2, the lower cost wins",
                    *(line(f"f(x_{k + 1})", v) for k, v in zip(rivals[0, 1], duel, strict=True)),
                    best="min",
                ),
                equation(
                    "Child 2, w0",
                    line(
                        "σ = σ_0*c^t",
                        size,
                        σ_0=settings["change"],
                        c=settings["calm"],
                        t=iteration,
                    ),
                    line(
                        "x = u*a + (1 - u)*b + σ*z",
                        child,
                        u=share[1, 0],
                        a=first[1, 0],
                        b=second[1, 0],
                        σ=size,
                        z=push[1, 0],
                    ),
                ),
            ]
        )
        group[0] = best
        costs = costs_at(model, data, group)
        _keep(memory, "member", group)
        return group[int(np.argmin(costs))].copy()

    def company(self, memory):
        return _group(memory, "member", self.settings["members"]) if "member0" in memory else None


class CMAES(Blind):
    name = "CMAES"
    label = "CMA-ES"
    formula = "sample from a Gaussian\nupdate mean, step size and covariance from the better half"
    description = (
        "Samples from a normal distribution and adapts its covariance to the shape of the valley."
    )
    hyperparameters = (
        Hyperparameter("throws", "Samples per step", 8, 4, 40, whole=True),
        Hyperparameter("reach", "Initial spread", 1.0, 1e-6, 1000),
        SEED,
    )
    company_shape = "points"

    def step(self, model, data, current_w, iteration, memory):
        # The usual constants of Hansen's tutorial.
        n, count = current_w.size, self.settings["throws"]
        weights = math.log((count + 1) / 2) - np.log(np.arange(1, count // 2 + 1))
        weights = weights / weights.sum()
        useful = 1 / (weights**2).sum()
        path_share = (4 + useful / n) / (n + 4 + 2 * useful / n)
        size_share = (useful + 2) / (n + useful + 5)
        rank_one = 2 / ((n + 1.3) ** 2 + useful)
        rank_many = min(1 - rank_one, 2 * (useful - 2 + 1 / useful) / ((n + 2) ** 2 + useful))
        rank_many = max(rank_many, 0.0)
        damping = 1 + 2 * max(0.0, math.sqrt((useful - 1) / (n + 1)) - 1) + size_share
        usual = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n**2))

        width = float(memory.get("width", np.array([self.settings["reach"]]))[0])
        shape = _group(memory, "shape", n) if "shape0" in memory else np.eye(n)
        path, trend = memory.get("path", np.zeros(n)), memory.get("trend", np.zeros(n))
        taken = float(memory.get("taken", np.zeros(1))[0]) + 1

        spread, ways = np.linalg.eigh(shape)
        spread = np.sqrt(np.maximum(spread, 1e-20))
        throws = (self.chance(iteration).normal(size=(count, current_w.size)) * spread) @ ways.T
        places = current_w + width * throws
        order = np.argsort(costs_at(model, data, places), kind="stable")[: count // 2]
        moved = weights @ throws[order]
        new_w = current_w + width * moved

        even = ways @ ((ways.T @ moved) / spread)
        trend = (1 - size_share) * trend
        trend = trend + math.sqrt(size_share * (2 - size_share) * useful) * even
        long = float(np.linalg.norm(trend))
        calm = long / math.sqrt(1 - (1 - size_share) ** (2 * taken)) < (1.4 + 2 / (n + 1)) * usual
        path = (1 - path_share) * path
        if calm:
            path = path + math.sqrt(path_share * (2 - path_share) * useful) * moved
        lost = 0.0 if calm else path_share * (2 - path_share)
        shape = (
            (1 - rank_one - rank_many + rank_one * lost) * shape
            + rank_one * np.outer(path, path)
            + rank_many * (throws[order].T * weights) @ throws[order]
        )
        old_width = width
        width *= math.exp(min((size_share / damping) * (long / usual - 1), 1.0))
        self.tell(
            lambda: [
                terms(
                    "Weighted mean of the best samples, w0",
                    "λ_{}*y_{}",
                    zip(weights, throws[order][:, 0], strict=True),
                    ("y", moved[0]),
                ),
                equation(
                    "Mean",
                    line(
                        "m = m_old + σ_old*y",
                        new_w[0],
                        m_old=current_w[0],
                        σ_old=old_width,
                        y=moved[0],
                    ),
                ),
                equation(
                    "Step size",
                    line(
                        "σ = σ_old*exp(min(c/d*(L/E - 1), 1))",
                        width,
                        σ_old=old_width,
                        c=size_share,
                        d=damping,
                        L=long,
                        E=usual,
                    ),
                ),
                equation(
                    "Covariance matrix",
                    line("C_00", (shape[0, 0] + shape[0, 0]) / 2),
                    line("C_01", (shape[0, 1] + shape[1, 0]) / 2),
                    line("C_11", shape[1, 1]),
                ),
            ]
        )
        shape = (shape + shape.T) / 2
        memory.update(
            width=np.array([width]), path=path, trend=trend, taken=np.array([taken]),
        )  # fmt: skip
        _keep(memory, "shape", shape)
        _keep(memory, "throw", places)
        return new_w

    def company(self, memory):
        return _group(memory, "throw", self.settings["throws"]) if "throw0" in memory else None


class BayesianSearch(Blind):
    name = "BayesianSearch"
    label = "Bayesian optimization"
    formula = "fit a Gaussian process to all evaluations\nw ← maximum of the expected improvement"
    description = (
        "Fits a surrogate model with uncertainty to the few points evaluated so far and "
        "picks the most promising next point. For cost functions that take hours to evaluate."
    )
    any_count = False
    hyperparameters = (
        Hyperparameter("tries", "Candidate points", 40, 5, 60, whole=True),
        Hyperparameter("curious", "Exploration ξ", 0.01, 0, 10),
        SEED,
    )
    company_shape = "points"

    def step(self, model, data, current_w, iteration, memory):
        view = model.view(data)
        center, half = np.array(view.center), np.array(view.half)
        tried = int(memory.get("count", np.zeros(1))[0])
        if not tried:
            memory["place0"], tried = current_w, 1
        places = (_group(memory, "place", tried) - center) / half
        rng = self.chance(iteration)
        # Fixed places all over the view, and new ones around the best one so far.
        axis = (np.arange(20) + 0.5) / 10 - 1
        grid = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
        costs = costs_at(model, data, center + half * places)
        finite = np.isfinite(costs)
        costs = np.where(finite, costs, costs[finite].max() if finite.any() else 0.0)
        # Costs of very different size become a gentle landscape in their logarithm.
        heights = np.log(costs - costs.min() + 1e-3 * max(float(np.ptp(costs)), 1e-300))
        heights = (heights - heights.mean()) / max(float(heights.std()), 1e-12)
        best = places[int(np.argmin(costs))]
        near = np.repeat([[0.1], [0.02]], 50, axis=0)
        grid = np.concatenate([grid, np.clip(best + near * rng.normal(size=(100, 2)), -1, 1)])
        guess, doubt = _guess(places, heights, grid)
        gain = heights.min() - self.settings["curious"] - guess
        part = gain / doubt
        expected = gain * _below(part) + doubt * np.exp(-(part**2) / 2) / math.sqrt(2 * math.pi)
        at = int(np.argmax(expected))
        self.tell(
            lambda: [
                equation(
                    "Expected improvement at the chosen point",
                    line(
                        "d = f_min - ξ - μ",
                        gain[at],
                        f_min=heights.min(),
                        ξ=self.settings["curious"],
                        μ=guess[at],
                    ),
                    line("z = d/σ", part[at], d=gain[at], σ=doubt[at]),
                    note("Φ, normal distribution function at z", _below(part)[at]),
                    line(
                        "φ = exp(-z^2/2)/sqrt(2*pi)",
                        np.exp(-(part[at] ** 2) / 2) / math.sqrt(2 * math.pi),
                        z=part[at],
                    ),
                    line(
                        "EI = d*Φ + σ*φ",
                        expected[at],
                        d=gain[at],
                        Φ=_below(part)[at],
                        σ=doubt[at],
                        φ=np.exp(-(part[at] ** 2) / 2) / math.sqrt(2 * math.pi),
                    ),
                ),
            ]
        )
        w = center + half * grid[at]
        memory[f"place{tried}"], memory["count"] = w, np.array([tried + 1.0])
        return w

    def finished(self, iteration):
        return iteration >= self.settings["tries"]

    def company(self, memory):
        count = int(memory.get("count", np.zeros(1))[0])
        if not count:
            return None
        # The list has the same length at every step. Places still to come are no numbers.
        most = self.settings["tries"] + 1
        shown = np.full((most, 2), np.nan)
        shown[: min(count, most)] = _group(memory, "place", min(count, most))
        return shown


WIDE = 0.35  # how far the cost of a place says something about its surroundings


def _guess(places, heights, wanted) -> tuple[np.ndarray, np.ndarray]:
    """What a Gaussian process expects at other places, and how unsure it is there."""

    def alike(a, b):
        far = np.sqrt(5 * ((a[:, None] - b[None]) ** 2).sum(axis=2)) / WIDE
        return (1 + far + far**2 / 3) * np.exp(-far)

    among = alike(places, places) + 1e-6 * np.eye(len(places))
    towards = alike(wanted, places)
    solved = np.linalg.solve(among, np.column_stack([heights, towards.T]))
    doubt = np.sqrt(np.maximum(1 - (towards * solved[:, 1:].T).sum(axis=1), 1e-12))
    return towards @ solved[:, 0], doubt


def _below(part: np.ndarray) -> np.ndarray:
    """The chance that a normal number lies below."""
    return np.array([0.5 * math.erfc(-p / math.sqrt(2)) for p in part.tolist()])
