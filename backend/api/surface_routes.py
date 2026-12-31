"""The HTTP interface of the surfaces and the walks on them."""

import numpy as np
from flask import Blueprint, jsonify, request

from algorithms import ALGORITHMS, BaseAlgorithm
from algorithms.own_rule import read_rule
from api import requests as read
from core.errors import InvalidInput
from models import BaseModel
from models.own_function import Window
from recipes.notebook import Walker, notebook
from recipes.worked import can_show, told_steps, worked_steps
from services import DataService, Dataset
from services.surfaces.analysis_service import analyze
from services.surfaces.batch_service import batch_grounds
from services.surfaces.catalog import catalog, describe_dataset, describe_model
from services.surfaces.cost_surface_service import CostSurfaceService
from services.surfaces.function_service import PREFIX, FunctionService, describe_function, made_up
from services.surfaces.model_service import ModelService
from services.surfaces.reading_service import explain_function
from services.surfaces.search_service import search_learning_rate
from services.surfaces.settings_service import search_settings
from services.surfaces.simulation_service import SimulationService, finite
from services.surfaces.slice_service import slices
from services.surfaces.starts_service import try_starts

MAX_STEPS = 5000
SHOWN_POINTS = 1000


def create_surface_api() -> Blueprint:
    api = Blueprint("api", __name__)
    data_service = DataService()
    surface_service = CostSurfaceService()
    simulation_service = SimulationService()
    function_service = FunctionService()
    model_service = ModelService()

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
        body = read.json_body()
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
        body = read.json_body()
        given = read.table(body, "settings")
        return jsonify(describe_model(model_service.configure(read.text(body, "model"), given)))

    @api.get("/made_up_function")
    def made_up_function():
        return jsonify(made_up(read.argument(request.args, "seed", int, 0, 0, 2**31 - 1)))

    @api.post("/read_rule")
    def read_the_rule():
        """How a typed-in algorithm was understood, or what is wrong with it."""
        body = read.json_body()
        return jsonify(read_rule(read.text(body, "rule")).explain(read.table(body, "settings")))

    @api.post("/generate_data")
    def generate_data():
        body = read.json_body()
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
        body = read.json_body()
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
        body = read.json_body()
        model, data = chosen(body)
        if model.task is None:
            raise InvalidInput(f"{model.label} makes no predictions")
        x = np.linspace(data.x.min(), data.x.max(), 80)
        y = model.predict_with(data, x, read.point(body, "w"))
        return jsonify({"x": x.tolist(), "y": finite(y)})

    @api.get("/get_cost_surface")
    def get_cost_surface():
        """The surface as a mesh, for clients with a 3D engine."""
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
        body = read.json_body()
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
        body = read.json_body()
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

    @api.post("/worked_steps")
    def worked():
        """Some steps of a walk line by line: every formula, and the numbers it was worked out with.

        `can_show` is false for algorithms that work with many places at once. They say the equations
        of one of their places as `told`: core/told.py.
        """
        body = read.json_body()
        model, data = chosen(body)
        algorithm = chosen_algorithm(body, model)(read.table(body, "hyperparameters"))
        first = read.whole_number(body, "first", 0, 0, MAX_STEPS)
        many = read.whole_number(body, "count", 20, 1, 100)
        walk = model, algorithm, data, read.point(body, "start"), first, many
        if not can_show(algorithm):
            return jsonify({"can_show": False, "steps": [], "told": told_steps(*walk)})
        return jsonify({"can_show": True, "steps": worked_steps(*walk)})

    @api.post("/notebook")
    def make_notebook():
        """The walks on the page as a notebook that needs nothing of this app."""
        body = read.json_body()
        model, data = chosen(body)
        given = body.get("walkers")
        if not isinstance(given, list) or not 1 <= len(given) <= 3:
            raise InvalidInput("walkers must be a list of one to three algorithms")
        walkers = []
        for k, one in enumerate(given, 1):
            if not isinstance(one, dict):
                raise InvalidInput("Every walker must be an object")
            algorithm = chosen_algorithm(one, model)(read.table(one, "hyperparameters"))
            name = read.optional_text(one, "name")[:80] or algorithm.label
            taken = any(name == other.name for other in walkers)
            walkers.append(Walker(f"{name} ({k})" if taken else name, algorithm))
        steps = read.whole_number(body, "max_steps", 500, 1, MAX_STEPS)
        return jsonify(notebook(model, data, read.point(body, "start"), steps, walkers))

    @api.post("/batch_grounds")
    def grounds():
        """For some steps of an algorithm that reads a few rows: the surface those rows make."""
        body = read.json_body()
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
        body = read.json_body()
        model, data = chosen(body)
        return jsonify(slices(model, data, read.points(body, "places", 50)))

    @api.post("/search_learning_rate")
    def search():
        body = read.json_body()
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
        body = read.json_body()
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

    @api.post("/search_hyperparameter")
    def settings():
        body = read.json_body()
        data = data_service.get_data(read.text(body, "data_id"))
        return jsonify(search_settings(read.text(body, "model"), data))

    return api
