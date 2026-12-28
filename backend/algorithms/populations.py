"""Algorithms that never ask for the slope: groups of points, chance, and a map of guesses."""

import math

import numpy as np

from algorithms.base_algorithm import BLIND, SEED, BaseAlgorithm, Hyperparameter

TRIAL_JUMPS = 20
REACH = Hyperparameter("reach", "Width at the start", 1.0, 1e-6, 1000)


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
    formula = "worst corner ← mirrored through the others\nstretched, shortened or all pulled in"
    description = (
        "A triangle that flips downhill. It compares the costs of its three corners, grows on open "
        "ground and folds up in the valley. The ball is its lowest corner."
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
        if cost < costs[0]:
            further, lower = at(-2.0)
            corners[-1], costs[-1] = (further, lower) if lower < cost else (mirrored, cost)
        elif cost < costs[-2]:
            corners[-1], costs[-1] = mirrored, cost
        else:
            nearer, lower = at(-0.5 if cost < costs[-1] else 0.5)
            if lower < min(cost, costs[-1]):
                corners[-1], costs[-1] = nearer, lower
            else:
                corners[1:] = (corners[1:] + corners[0]) / 2
                costs[1:] = costs_at(model, data, corners[1:])
        _keep(memory, "corner", corners)
        return corners[int(np.argmin(costs))].copy()

    def company(self, memory):
        if "corner0" not in memory:
            return None
        return _group(memory, "corner", memory["corner0"].size + 1)


class SimulatedAnnealing(Blind):
    name = "SimulatedAnnealing"
    label = "Simulated annealing"
    formula = "w ← w + a random jump\nif it is lower, or with the chance exp(−rise / heat)"
    description = (
        "A random walk that cools down. While it is hot it also climbs, and so leaves valleys. "
        "As it gets colder it only goes down."
    )
    hyperparameters = (
        REACH,
        Hyperparameter("heat", "Heat at the start", 0.3, 0, 1e6),
        Hyperparameter("cooling", "Heat kept per step", 0.98, 0.5, 1),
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
    formula = "v ← inertia · v + pull to its own best + pull to the best of all\nx ← x + v"
    description = (
        "A flock of points. Each one flies on, and is drawn to the lowest place it has seen and to "
        "the lowest any of them has seen. The ball stands there."
    )
    hyperparameters = (
        Hyperparameter("birds", "Points", 12, 2, 40, whole=True),
        Hyperparameter("reach", "Width at the start", 2.0, 1e-6, 1000),
        Hyperparameter("inertia", "Inertia", 0.72, 0, 1),
        Hyperparameter("own", "Pull to its own best", 1.5, 0, 4),
        Hyperparameter("all", "Pull to the best of all", 1.5, 0, 4),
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
        for name, places in (("bird", birds), ("way", ways), ("best", best)):
            _keep(memory, name, places)
        return best[int(np.argmin(lowest))].copy()

    def company(self, memory):
        return _group(memory, "bird", self.settings["birds"]) if "bird0" in memory else None


class DifferentialEvolution(Blind):
    name = "DifferentialEvolution"
    label = "Differential evolution"
    formula = "try = a + force · (b − c), with a, b, c from the group\nkeep it if it is lower"
    description = (
        "Every point tries a jump made from the difference of two others. Far apart they jump far, "
        "close together they jump short, so the steps fit the ground by themselves."
    )
    hyperparameters = (
        Hyperparameter("members", "Points", 12, 4, 40, whole=True),
        Hyperparameter("reach", "Width at the start", 2.0, 1e-6, 1000),
        Hyperparameter("force", "Force", 0.7, 0, 2),
        Hyperparameter("mix", "Chance to take over a number", 0.9, 0, 1),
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
        group, costs = np.where(better[:, None], tried, group), np.where(better, new, costs)
        _keep(memory, "member", group)
        return group[int(np.argmin(costs))].copy()

    def company(self, memory):
        return _group(memory, "member", self.settings["members"]) if "member0" in memory else None


class GeneticAlgorithm(Blind):
    name = "GeneticAlgorithm"
    label = "Genetic algorithm"
    formula = "parents: the lower of two at random\nchild = a mixture of both + a small change"
    description = (
        "Every step is a generation. Low points have more children, a child lies between its "
        "parents, and small random changes bring in new places. The best one always survives."
    )
    hyperparameters = (
        Hyperparameter("members", "Points", 20, 4, 40, whole=True),
        Hyperparameter("reach", "Width at the start", 2.0, 1e-6, 1000),
        Hyperparameter("change", "Size of a change", 0.3, 0, 1000),
        Hyperparameter("calm", "Change kept per step", 0.98, 0.5, 1),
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
        group = share * group[winners[0]] + (1 - share) * group[winners[1]]
        size = settings["change"] * settings["calm"] ** iteration
        group = group + size * rng.normal(size=(count, current_w.size))
        group[0] = best
        costs = costs_at(model, data, group)
        _keep(memory, "member", group)
        return group[int(np.argmin(costs))].copy()

    def company(self, memory):
        return _group(memory, "member", self.settings["members"]) if "member0" in memory else None


class CMAES(Blind):
    name = "CMAES"
    label = "CMA-ES"
    formula = "draw points from a Gaussian\nmove, stretch and turn it towards the better half"
    description = (
        "Throws a handful of points from a cloud and moves the cloud towards the good ones. The "
        "cloud learns the shape of the valley: it stretches along it and shrinks at the bottom."
    )
    hyperparameters = (
        Hyperparameter("throws", "Points per step", 8, 4, 40, whole=True),
        Hyperparameter("reach", "Width at the start", 1.0, 1e-6, 1000),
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
        width *= math.exp(min((size_share / damping) * (long / usual - 1), 1.0))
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
    label = "Bayesian optimisation"
    formula = "guess the surface from the places tried\nw ← where the largest gain is expected"
    description = (
        "Draws a map of the surface from the few places it has tried, with how sure it is of every "
        "place. It then tries where the most is to be gained. Made for costs that take hours."
    )
    any_count = False
    hyperparameters = (
        Hyperparameter("tries", "Places to try", 40, 5, 60, whole=True),
        Hyperparameter("curious", "Curiosity", 0.01, 0, 10),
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
        line = (np.arange(20) + 0.5) / 10 - 1
        grid = np.stack(np.meshgrid(line, line), axis=-1).reshape(-1, 2)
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
        w = center + half * grid[int(np.argmax(expected))]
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
