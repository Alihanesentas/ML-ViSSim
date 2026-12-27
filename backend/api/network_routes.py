"""The HTTP interface of the whole network."""

from flask import Blueprint, jsonify

from algorithms.schedules import CONSTANT, PLANS
from api import requests as read
from core.errors import InvalidInput
from models.activations import ACTIVATIONS
from services.data.plane_data import SHAPES, make_points
from services.networks.features import FEATURES, MOST, PLANE, check_points, own_feature
from services.networks.many_networks import train_algorithms, train_many
from services.networks.optimizers import OPTIMIZERS
from services.networks.split_service import VARY, train_splits
from services.networks.training_service import BEGINNINGS, Plan, TrainingService


def features_in(body: dict) -> tuple[str, ...]:
    """Known features by name, in the order of the table, and typed-in ones behind them."""
    names = body.get("features", list(PLANE))
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise InvalidInput("features must be a list of names and formulas")
    if not 1 <= len(names) <= MOST or len(set(names)) < len(names):
        raise InvalidInput(f"features needs 1 to {MOST} different ones")
    own = [name for name in names if name not in FEATURES]
    for name in own:
        own_feature(name)
    return (*(name for name in FEATURES if name in names), *own)


def create_network_api() -> Blueprint:
    api = Blueprint("network", __name__)
    training_service = TrainingService()

    @api.get("/network_choices")
    def network_choices():
        def named(table):
            return [{"name": name, "label": label} for name, label in table.items()]

        return jsonify(
            {
                "shape": named({k: v[0] for k, v in SHAPES.items()}),
                "activation": named({k: a.label for k, a in ACTIVATIONS.items()}),
                "beginning": named({k: v[0] for k, v in BEGINNINGS.items()}),
                "optimizer": [
                    {"name": name, "label": o.label, "rate": o.rate, "whole": o.whole}
                    for name, o in OPTIMIZERS.items()
                ],
                "schedule": named({name: label for name, (label, _plan) in PLANS.items()}),
            }
        )

    def training(new: int = 1000, new_wrong: bool = False):
        """The plan of a training, the points it learns from, and new ones of the same kind."""
        body = read.json_body()
        rows = read.whole_number(body, "rows", 200, 10, 2000)
        seed = read.whole_number(body, "data_seed", 0, 0, 2**31 - 2)
        kind = read.optional_text(body, "shape") or "moons"
        noise = read.number(body, "noise", 0.15, 0, 1)
        wrong = read.number(body, "wrong", 0, 0, 0.5)
        seen = make_points(kind, rows, noise, wrong, seed)
        # The labels of the new points are right unless asked otherwise: so learning mistakes shows.
        unseen = make_points(kind, new, noise, wrong if new_wrong else 0, seed + 1)
        plan = Plan(
            features=features_in(body),
            layers=read.sizes(body, "layers", (8, 8), 8, 32),
            activation=read.one_of(body, "activation", "tanh", ACTIVATIONS),
            beginning=read.one_of(body, "beginning", "xavier", BEGINNINGS),
            optimizer=read.one_of(body, "optimizer", "adam", OPTIMIZERS),
            rate=read.number(body, "rate", 0.01, 1e-6, 100),
            batch=read.whole_number(body, "batch", 32, 1, 2000),
            penalty=read.number(body, "penalty", 0, 0, 1),
            epochs=read.whole_number(body, "epochs", 200, 2, 2000),
            seed=read.whole_number(body, "seed", 0, 0, 2**31 - 1),
            schedule=read.one_of(body, "schedule", CONSTANT, PLANS),
        )
        check_points(seen.x, plan.features)
        check_points(unseen.x, plan.features)
        return plan, seen, unseen

    @api.post("/read_feature")
    def read_feature():
        """A typed-in feature as it was understood, taken apart so that the page can draw it."""
        feature = own_feature(read.text(read.json_body(), "formula"))
        return jsonify({"label": feature.written(), "tree": feature.tree})

    @api.post("/train_network")
    def train_network():
        """A whole training with all numbers of the network, and pictures of what it learned."""
        plan, seen, unseen = training()
        result = training_service.train(plan, seen, unseen)
        points = {"x": seen.x.tolist(), "y": seen.y.tolist()}
        return jsonify(result | {"points": points})

    @api.post("/train_many")
    def many():
        """The same training from sixteen beginnings, with what every network answers."""
        return jsonify(train_many(*training()))

    @api.post("/train_algorithms")
    def every_algorithm():
        """The same training once with every algorithm that there is for networks."""
        return jsonify(train_algorithms(*training()))

    @api.post("/train_splits")
    def splits():
        """Sixteen trainings with a train, a validation and a test part, and all their scores."""
        body = read.json_body()
        # A test meets wrong labels as well, so the points it stands for have as many of them.
        plan, points, world = training(2000, new_wrong=True)
        result = train_splits(
            plan,
            points,
            world,
            read.whole_number(body, "validation", 20, 5, 40) / 100,
            read.whole_number(body, "test", 20, 5, 40) / 100,
            read.whole_number(body, "split_seed", 0, 0, 2**31 - 17),
            read.one_of(body, "vary", "split", VARY),
        )
        return jsonify(result)

    return api
