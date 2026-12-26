"""The HTTP interface. It only reads requests and calls the services."""

from flask import Blueprint, jsonify, request

from algorithms import ALGORITHMS
from api import requests as read
from errors import InvalidInput
from models import MODELS
from services import DataService
from services.cost_surface_service import CostSurfaceService
from services.simulation_service import SimulationService


def create_api() -> Blueprint:
    api = Blueprint("api", __name__)
    data_service = DataService()
    surface_service = CostSurfaceService()
    simulation_service = SimulationService()

    @api.get("/get_cost_surface")
    def get_cost_surface():
        model = MODELS.get(request.args.get("model", "linear_regression"))
        data = data_service.get_data(request.args.get("data_id", "default_data"))
        return jsonify(surface_service.get_surface(model, data))

    @api.post("/calculate_next_step")
    def calculate_next_step():
        body = json_body()
        model = MODELS.get(read.text(body, "model"))
        data = data_service.get_data(read.text(body, "data_id"))
        algorithm = ALGORITHMS.get(read.text(body, "algorithm"))
        step = simulation_service.get_next_step(
            model,
            algorithm(read.table(body, "hyperparameters")),
            data,
            read.point(body, "current_w"),
            read.whole_number(body, "iteration", 0, 0, 10**9),
        )
        return jsonify(step)

    return api


def json_body() -> dict:
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise InvalidInput("The request must be a JSON object")
    return body
