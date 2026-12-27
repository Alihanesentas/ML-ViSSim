"""The HTTP interface. It only reads requests and calls the services."""

import numpy as np
from flask import Blueprint, jsonify, request

from algorithms import ALGORITHMS, BaseAlgorithm
from algorithms.own_rule import read_rule
from algorithms.schedules import CONSTANT, PLANS
from api import requests as read
from errors import InvalidInput
from models import BaseModel
from models.activations import ACTIVATIONS
from models.own_function import Window
from services import DataService, Dataset
from services.analysis_service import analyze
from services.batch_service import batch_grounds
from services.catalog import catalog, describe_dataset, describe_model
from services.cost_surface_service import CostSurfaceService
from services.features import FEATURES, PLANE
from services.function_service import PREFIX, FunctionService, describe_function, made_up
from services.many_networks import train_algorithms, train_many
from services.model_service import ModelService
from services.optimizers import OPTIMIZERS
from services.plane_data import SHAPES, make_points
from services.reading_service import explain_function
from services.search_service import search_learning_rate
from services.settings_service import search_settings
from services.simulation_service import SimulationService, finite
from services.slice_service import slices
from services.split_service import VARY, train_splits
from services.starts_service import try_starts
from services.training_service import BEGINNINGS, Plan, TrainingService

MAX_STEPS = 5000
SHOWN_POINTS = 1000


def create_api() -> Blueprint:
    api = Blueprint("api", __name__)
    data_service = DataService()
    surface_service = CostSurfaceService()
    simulation_service = SimulationService()
    function_service = FunctionService()
    model_service = ModelService()
    training_service = TrainingService()

    def chosen(names) -> tuple[BaseModel, Dataset]:
        """The model and dataset a request names, if they belong together."""
        name = read.text(names, "model")
        model = (function_service if name.startswith(PREFIX) else model_service).get(name)
        data = data_service.get_data(read.text(names, "data_id"))
        if not model.fits(data):
            raise InvalidInput(f"{model.label} needs {model.task} data, {data.name!r} is not")
        return model, data

    def chosen_algorithm(body: dict, model: BaseModel) -> type[BaseAlgorithm]:
        algorithm = ALGORITHMS.get(read.text(body, "algorithm"))
        if not algorithm.works_with(model):
            raise InvalidInput(f"{algorithm.label} needs data, {model.label} has none")
        return algorithm

    def query() -> dict:
        defaults = {"model": "linear_regression", "data_id": "default_data"}
        return defaults | request.args.to_dict()

    @api.get("/health")
    def health():
        return jsonify({"status": "ready"})

    @api.get("/catalog")
    def get_catalog():
        return jsonify(catalog(data_service))

    def typed_function():
        """The function in a request: its text, its loss, its parameters and its range."""
        body = json_body()
        window = read.table(body, "window")
        ranges = [read.point(window, axis).tolist() for axis in ("w0", "w1")]
        parameters = read.table(body, "parameters")
        return (
            read.optional_text(body, "formula"),
            read.optional_text(body, "loss"),
            {name: read.number(parameters, name, 1, -1e6, 1e6) for name in parameters},
            Window(*zip(*ranges, strict=True)),
        )

    @api.post("/define_function")
    def define_function():
        """A typed-in cost surface. Its name can be used as a model from then on."""
        function = function_service.define(*typed_function())
        return jsonify(describe_model(function) | describe_function(function))

    @api.post("/read_function")
    def read_the_function():
        """How a typed-in function is understood, or what is wrong with it."""
        return jsonify(explain_function(function_service.read(*typed_function())))

    @api.post("/configure_model")
    def configure_model():
        """A built-in model with other settings. Its name can be used as a model from then on."""
        body = json_body()
        given = read.table(body, "settings")
        return jsonify(describe_model(model_service.configure(read.text(body, "model"), given)))

    @api.get("/made_up_function")
    def made_up_function():
        return jsonify(made_up(read.argument(request.args, "seed", int, 0, 0, 2**31 - 1)))

    @api.post("/read_rule")
    def read_the_rule():
        """How a typed-in algorithm was understood, or what is wrong with it."""
        body = json_body()
        return jsonify(read_rule(read.text(body, "rule")).explain(read.table(body, "settings")))

    @api.post("/generate_data")
    def generate_data():
        body = json_body()
        data = data_service.generate(
            read.optional_text(body, "pattern") or "line",
            read.whole_number(body, "samples", 200, 10, 10_000),
            read.number(body, "noise", 0.3, 0, 10),
            read.number(body, "outliers", 0, 0, 0.5),
            read.whole_number(body, "seed", 0, 0, 2**31 - 1),
            read.optional_text(body, "name")[:60],
            read.optional_text(body, "formula"),
        )
        return jsonify(describe_dataset(data))

    @api.post("/import_data")
    def import_data():
        body = json_body()
        data = data_service.load_user_data(
            read.text(body, "content"),
            read.optional_text(body, "name")[:60],
            read.optional_text(body, "x_column"),
            read.optional_text(body, "y_column"),
            read.flag(body, "standardize", True),
        )
        return jsonify(describe_dataset(data))

    @api.get("/data")
    def get_points():
        """The points of a dataset to draw. A large one is thinned out evenly."""
        data = data_service.get_data(request.args.get("data_id", "default_data"))
        rows = np.unique(np.linspace(0, data.size - 1, min(data.size, SHOWN_POINTS)).astype(int))
        return jsonify({"x": data.x[rows].tolist(), "y": data.y[rows].tolist(), "size": data.size})

    @api.post("/predict")
    def predict():
        """The line or curve a model draws through the data at one position."""
        body = json_body()
        model, data = chosen(body)
        if model.task is None:
            raise InvalidInput(f"{model.label} makes no predictions")
        x = np.linspace(data.x.min(), data.x.max(), 80)
        y = model.predict_with(data, x, read.point(body, "w"))
        return jsonify({"x": x.tolist(), "y": finite(y)})

    @api.get("/get_cost_surface")
    def get_cost_surface():
        """The mesh for the Unity client."""
        surface = surface_service.get_surface(
            *chosen(query()),
            read.argument(request.args, "resolution", int, 20, 2, 200),
            read.argument(request.args, "bound", float, 10.0, 0.001, 1000),
        )
        return jsonify(surface)

    @api.get("/cost_grid")
    def get_cost_grid():
        """The same surface as plain lists, over a range that suits the data."""
        resolution = read.argument(request.args, "resolution", int, 80, 2, 200)
        return jsonify(surface_service.get_grid(*chosen(query()), resolution))

    @api.get("/analyze")
    def get_analysis():
        return jsonify(analyze(*chosen(query())))

    @api.post("/calculate_next_step")
    def calculate_next_step():
        body = json_body()
        model, data = chosen(body)
        algorithm = chosen_algorithm(body, model)
        step = simulation_service.get_next_step(
            model,
            algorithm(read.table(body, "hyperparameters")),
            data,
            read.point(body, "current_w"),
            read.whole_number(body, "iteration", 0, 0, 10**9),
            read.optional_text(body, "state"),
        )
        return jsonify(step)

    @api.post("/run_simulation")
    def run_simulation():
        body = json_body()
        model, data = chosen(body)
        algorithm = chosen_algorithm(body, model)
        run = simulation_service.run(
            model,
            algorithm(read.table(body, "hyperparameters")),
            data,
            read.point(body, "start"),
            read.whole_number(body, "max_steps", 500, 1, MAX_STEPS),
        )
        return jsonify(run)

    @api.post("/batch_grounds")
    def grounds():
        """For some steps of an algorithm that reads a few rows: the surface those rows make."""
        body = json_body()
        model, data = chosen(body)
        algorithm = chosen_algorithm(body, model)
        result = batch_grounds(
            model,
            algorithm(read.table(body, "hyperparameters")),
            data,
            read.whole_number(body, "first", 0, 0, MAX_STEPS),
            read.whole_number(body, "count", 50, 1, 100),
        )
        return jsonify(result)

    @api.post("/slices")
    def cut():
        """The cost along w0 and along w1 through some places, and what single rows cost there."""
        body = json_body()
        model, data = chosen(body)
        return jsonify(slices(model, data, read.points(body, "places", 50)))

    @api.post("/search_learning_rate")
    def search():
        body = json_body()
        model, data = chosen(body)
        result = search_learning_rate(
            simulation_service,
            model,
            chosen_algorithm(body, model),
            read.table(body, "hyperparameters"),
            data,
            read.point(body, "start"),
            read.whole_number(body, "max_steps", 300, 1, 1000),
            read.whole_number(body, "count", 25, 3, 40),
        )
        return jsonify(result)

    @api.post("/try_starts")
    def starts():
        body = json_body()
        model, data = chosen(body)
        algorithm = chosen_algorithm(body, model)
        result = try_starts(
            model,
            algorithm(read.table(body, "hyperparameters")),
            data,
            read.whole_number(body, "max_steps", 300, 1, 1000),
            read.whole_number(body, "side", 12, 2, 24),
            body.get("paths") is True,
        )
        return jsonify(result)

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
                    {"name": name, "label": o.label, "rate": o.rate}
                    for name, o in OPTIMIZERS.items()
                ],
                "schedule": named({name: label for name, (label, _plan) in PLANS.items()}),
            }
        )

    def training(new: int = 1000, new_wrong: bool = False):
        """The plan of a training, the points it learns from, and new ones of the same kind."""
        body = json_body()
        rows = read.whole_number(body, "rows", 200, 10, 2000)
        seed = read.whole_number(body, "data_seed", 0, 0, 2**31 - 2)
        kind = read.optional_text(body, "shape") or "moons"
        noise = read.number(body, "noise", 0.15, 0, 1)
        wrong = read.number(body, "wrong", 0, 0, 0.5)
        seen = make_points(kind, rows, noise, wrong, seed)
        # The labels of the new points are right unless asked otherwise: so learning mistakes shows.
        unseen = make_points(kind, new, noise, wrong if new_wrong else 0, seed + 1)
        plan = Plan(
            features=read.some_of(body, "features", PLANE, FEATURES),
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
        return plan, seen, unseen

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
        body = json_body()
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

    @api.post("/search_hyperparameter")
    def settings():
        body = json_body()
        data = data_service.get_data(read.text(body, "data_id"))
        return jsonify(search_settings(read.text(body, "model"), data))

    return api


def json_body() -> dict:
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise InvalidInput("The request must be a JSON object")
    return body
