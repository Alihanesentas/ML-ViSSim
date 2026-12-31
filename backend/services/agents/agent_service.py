"""An agent that learns to cross a maze by trying, and the truth to measure it against."""

from dataclasses import dataclass
from math import inf
from random import Random

import numpy as np

from core.errors import InvalidInput
from services.agents.maze import FREE, GOAL, PIT, PRIZE, SMALL, Maze

RULES = {"q": "Q-learning", "sarsa": "SARSA", "expected": "Expected SARSA"}
MOST_FRAMES = 80
MOST_MOVES = 1_500_000


@dataclass(frozen=True)
class World:
    """What the agent gets and what it does not know. Every move costs, also into a wall."""

    maze: Maze
    goal: float = 10.0
    pit: float = 10.0
    cost: float = 0.05
    slip: float = 0.0  # how often the floor pushes to one of the two sides instead

    @property
    def rewards(self) -> list[float]:
        """What a move gives, by the cell it ends in."""
        extra = {GOAL: self.goal, PIT: -self.pit, PRIZE: SMALL * self.goal}
        return [extra.get(cell, 0.0) - self.cost for cell in self.maze.cells]


@dataclass(frozen=True)
class Habits:
    """How the agent learns. The same habits in the same world give the same numbers."""

    rate: float = 0.5
    discount: float = 0.97
    explore: float = 0.3
    explore_end: float = 0.02
    decay: float = 0.98
    guess: float = 0.0  # what it expects of every move before it has tried it
    episodes: int = 300
    limit: int = 300  # an episode is broken off after this many moves
    seed: int = 0

    def exploration(self, episode: int) -> float:
        """How often it moves at random in an episode. The first one is number 0."""
        return max(self.explore_end, self.explore * self.decay**episode)


class AgentService:
    def train(self, world: World, habits: Habits, rules: tuple[str, ...]) -> dict:
        if habits.episodes * habits.limit * len(rules) > MOST_MOVES:
            raise InvalidInput(
                "This is too long: use fewer episodes, a lower limit of moves or fewer agents"
            )
        maze, distances = world.maze, world.maze.distances()
        truth = best_values(world, habits.discount)
        inside = np.array([cell for cell in sorted(distances) if maze.cells[cell] == FREE])
        return {
            "maze": {
                "rows": maze.rows,
                "columns": maze.columns,
                "cells": list(maze.cells),
                "start": maze.start,
                "rewards": world.rewards,
                "shortest": maze.shortest(),
                "reachable": inside.tolist(),
            },
            "truth": truth.tolist(),
            "best": float(truth[maze.start].max()),
            "agents": [self._agent(rule, world, habits, truth, inside) for rule in rules],
        }

    def _agent(self, rule: str, world: World, habits: Habits, truth, inside) -> dict:
        shown = set(_frames(habits.episodes))
        goal = truth[inside].max(axis=1)
        history = {name: [] for name in ("reward", "moves", "end", "visited")}
        errors, largest, frames = [], [], []

        def measure(table: np.ndarray):
            off = np.abs(table[inside].max(axis=1) - goal)
            errors.append(float(np.sqrt((off**2).mean())))
            largest.append(float(off.max()))

        before = np.full((len(world.maze.cells), 4), habits.guess)
        measure(before)
        for episode, walk in enumerate(learn(rule, world, habits)):
            table = np.array(walk["table"])
            measure(table)
            for name, kept in history.items():
                kept.append(walk[name])
            if episode in shown:
                frames.append(
                    {
                        "episode": episode + 1,
                        "explore": habits.exploration(episode),
                        # The table before the walk. Every move then changes one number of it.
                        "table": before.tolist(),
                        "places": walk["places"],
                        "actions": walk["actions"],
                        "values": walk["values"],
                        # What every move was calculated with, for the equations of the page.
                        "before": walk["before"],
                        "ahead": walk["ahead"],
                        "aims": walk["aims"],
                        "slips": walk["slips"],
                        "worth": worth(world, table, habits.discount),
                    }
                )
            before = table
        return {
            "rule": rule,
            "history": history | {"error": errors, "largest_error": largest},
            "frames": frames,
        }


def learn(rule: str, world: World, habits: Habits):
    """Yields every episode as it was walked, with the whole table after it."""
    rng = Random(habits.seed)
    maze, rewards = world.maze, world.rewards
    cells, targets, slip = maze.cells, maze.targets, world.slip
    rate, discount = habits.rate, habits.discount
    table = [[habits.guess] * 4 for _ in cells]
    visited = {maze.start}

    def choose(cell: int) -> int:
        """Mostly the best move, sometimes any. Among equally good ones chance decides."""
        if explore and rng.random() < explore:
            return rng.randrange(4)
        values = table[cell]
        most = max(values)
        if values.count(most) == 1:
            return values.index(most)
        return rng.choice([way for way in range(4) if values[way] == most])

    for episode in range(habits.episodes):
        explore = habits.exploration(episode)
        cell, total, end = maze.start, 0.0, FREE
        action = choose(cell)
        places, actions, values, slips = [cell], [], [], []
        olds, aheads, aims = [], [], []
        for move in range(habits.limit):
            way = action
            if slip and rng.random() < slip:
                way = (action + rng.choice((1, 3))) % 4
                slips.append(move)
            there = targets[cell][way]
            reward, end = rewards[there], cells[there]
            after = ahead = None
            if end != FREE:
                aim = reward
            elif rule == "sarsa":
                after = choose(there)
                ahead = table[there][after]
                aim = reward + discount * ahead
            else:
                ahead = max(table[there])
                if rule == "expected":
                    ahead = (1 - explore) * ahead + explore * sum(table[there]) / 4
                aim = reward + discount * ahead
            olds.append(table[cell][action])
            aheads.append(ahead)
            aims.append(aim)
            table[cell][action] += rate * (aim - table[cell][action])
            places.append(there)
            actions.append(action)
            values.append(table[cell][action])
            total += reward
            visited.add(there)
            cell = there
            if end != FREE:
                break
            action = choose(there) if after is None else after
        yield {
            "table": table,
            "places": places,
            "actions": actions,
            "values": values,
            "before": olds,
            "ahead": aheads,
            "aims": aims,
            "slips": slips,
            "reward": total,
            "moves": len(actions),
            "end": end,
            "visited": sum(cells[place] == FREE for place in visited),
        }


def _moves(world: World) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where every way leads, what it gives, and 1 where the episode goes on from there."""
    targets = np.array(world.maze.targets)
    going = (np.array(world.maze.cells) == FREE).astype(float)
    return targets, np.array(world.rewards)[targets], going[targets]


def _pushed(ways: np.ndarray, slip: float) -> np.ndarray:
    """From what each way gives to what each decision gives: the floor may push to a side."""
    sides = np.roll(ways, 1, axis=1) + np.roll(ways, -1, axis=1)
    return (1 - slip) * ways + slip / 2 * sides


def best_values(world: World, discount: float) -> np.ndarray:
    """What every decision is really worth when all later ones are the best: value iteration."""
    targets, rewards, going = _moves(world)
    # Where nobody ever stands and decides, there is nothing to find out.
    reached = [there for there in world.maze.distances() if world.maze.cells[there] == FREE]
    inside = np.zeros((len(targets), 1))
    inside[reached] = 1
    table, change = np.zeros(targets.shape), inf
    while True:
        ahead = rewards + discount * going * table.max(axis=1)[targets]
        new = _pushed(ahead, world.slip) * inside
        before, change = change, float(np.abs(new - table).max())
        table = new
        # The values are off by no more than the last change times discount / (1 - discount).
        if change * discount <= 1e-11 * (1 - discount) * max(1.0, float(np.abs(table).max())):
            break
        if change < 1e-12 and change >= before:
            break  # only rounding is left
    return table


def worth(world: World, table: np.ndarray, discount: float) -> float:
    """What walking from the start by this table really brings on average, without exploring."""
    targets, rewards, going = _moves(world)
    best = table == table.max(axis=1, keepdims=True)
    chosen = best / best.sum(axis=1, keepdims=True)
    # Being pushed is the same to both sides, so ways and decisions can change places.
    ways = _pushed(chosen, world.slip)
    onward = ways * going
    # Only the places met on the way count. That is often a short list, so it is quickly solved.
    met = _met(world.maze.start, targets, onward > 0)
    place = np.zeros(len(targets), dtype=int)
    place[met] = np.arange(len(met))
    row, way = np.nonzero(onward[met])
    system = np.eye(len(met))
    np.subtract.at(system, (row, place[targets[met][row, way]]), discount * onward[met][row, way])
    values = np.linalg.solve(system, (ways * rewards)[met].sum(axis=1))
    return float(values[place[world.maze.start]])


def _met(start: int, targets: np.ndarray, taken: np.ndarray) -> np.ndarray:
    """Every cell that can be met from the start by the ways taken, in rising order."""
    known, new = np.zeros(len(targets), dtype=bool), np.array([start])
    while new.size:
        known[new] = True
        ahead = targets[new][taken[new]]
        new = np.unique(ahead[~known[ahead]])
    return np.flatnonzero(known)


def _frames(count: int) -> list[int]:
    """The episodes to show. Most is learned early, so the first ones are not left out."""
    if count <= MOST_FRAMES:
        return list(range(count))
    early = np.geomspace(1, count, MOST_FRAMES // 2) - 1
    even = np.linspace(0, count - 1, MOST_FRAMES // 2)
    return sorted(set(np.concatenate([early, even]).round().astype(int).tolist()))
