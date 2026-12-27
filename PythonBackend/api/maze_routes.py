"""The learning agent: which mazes there are, and a whole training in one of them."""

from flask import Blueprint, jsonify

from api import requests as read
from api.routes import json_body
from errors import InvalidInput
from services.agent_service import RULES, AgentService, Habits, World
from services.maze import KINDS, make_maze


def create_maze_api() -> Blueprint:
    api = Blueprint("maze", __name__)
    service = AgentService()

    @api.get("/maze_choices")
    def maze_choices():
        def named(table):
            return [{"name": name, "label": label} for name, label in table.items()]

        return jsonify({"kind": named(KINDS), "rules": named(RULES)})

    @api.post("/train_agent")
    def train_agent():
        """Every episode of one to three agents, and the exact steps and tables of some of them."""
        body = json_body()
        maze = make_maze(
            read.one_of(body, "kind", "rooms", KINDS),
            read.whole_number(body, "size", 11, 5, 20),
            read.whole_number(body, "pits", 0, 0, 40),
            read.whole_number(body, "maze_seed", 0, 0, 2**31 - 1),
            _cells(body, "changed"),
        )
        world = World(
            maze,
            goal=read.number(body, "goal", 10, 0, 1000),
            pit=read.number(body, "pit", 10, 0, 1000),
            cost=read.number(body, "cost", 0.05, 0, 100),
            slip=read.number(body, "slip", 0, 0, 1),
        )
        habits = Habits(
            rate=read.number(body, "rate", 0.5, 0.001, 1),
            discount=read.number(body, "discount", 0.97, 0, 0.999),
            explore=read.number(body, "explore", 0.3, 0, 1),
            explore_end=read.number(body, "explore_end", 0.02, 0, 1),
            decay=read.number(body, "decay", 0.98, 0, 1),
            guess=read.number(body, "guess", 0, -1000, 1000),
            episodes=read.whole_number(body, "episodes", 300, 1, 2000),
            limit=read.whole_number(body, "limit", 300, 1, 2000),
            seed=read.whole_number(body, "seed", 0, 0, 2**31 - 1),
        )
        return jsonify(service.train(world, habits, _rules(body)))

    return api


def _rules(body: dict) -> tuple[str, ...]:
    value = body.get("rules", ["q"])
    if not isinstance(value, list) or not value or any(v not in list(RULES) for v in value):
        raise InvalidInput(f"rules must be a list of {', '.join(RULES)}")
    return tuple(dict.fromkeys(value))


def _cells(body: dict, key: str) -> tuple[int, ...]:
    value = body.get(key, [])
    if not isinstance(value, list) or any(type(v) is not int or v < 0 for v in value):
        raise InvalidInput(f"{key} must be a list of cells")
    return tuple(dict.fromkeys(value))
