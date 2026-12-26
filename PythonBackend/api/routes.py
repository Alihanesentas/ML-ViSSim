"""The HTTP interface. It only reads requests and calls the services."""

import numpy as np
from flask import Blueprint, jsonify, request

from algorithms import ALGORITHMS, BaseAlgorithm
from api import requests as read
from errors import InvalidInput
from models import MODELS, BaseModel
from services import DataService, Dataset
from services.analysis_service import analyze
from services.catalog import catalog, describe_dataset
from services.cost_surface_service import CostSurfaceService
from services.search_service import search_learning_rate
from services.settings_service import search_settings
from services.simulation_service import SimulationService
from services.starts_service import try_starts

MAX_STEPS = 5000
SHOWN_POINTS = 1000


def create_api() -> Blueprint:
    api = Blueprint("api", __name__)
    data_service = DataService()
    surface_service = CostSurfaceService()
    simulation_service = SimulationService()

    def chosen(names) -> tuple[BaseModel, Dataset]:
        """The model and dataset a request names, if they belong together."""
        model = MODELS.get(read.text(names, "model"))
        data = data_service.get_data(read.text(names, "data_id"))
        if model.task not in (None, data.task):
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
        return jsonify({"x": x.tolist(), "y": model.predict(x, read.point(body, "w")).tolist()})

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
