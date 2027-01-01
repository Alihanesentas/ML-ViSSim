"""Starts the Python backend of ML-ViSSim: `python app.py`."""

import logging
from argparse import ArgumentParser
from pathlib import Path

from flask import Flask, jsonify, request

from api.attention_routes import create_attention_api
from api.borders_routes import create_borders_api
from api.clusters_routes import create_clusters_api
from api.diffusion_routes import create_diffusion_api
from api.gan_routes import create_gan_api
from api.labs_routes import create_labs_api
from api.maze_routes import create_maze_api
from api.network_routes import create_network_api
from api.physics_routes import create_physics_api
from api.playground_routes import create_playground_api
from api.surface_routes import create_surface_api
from api.table_routes import create_table_api
from core import turns
from core.errors import SimulationError

WEB_CLIENT = Path(__file__).resolve().parent.parent / "frontend"

# One for every kind of simulation. A new one is one more line here.
PARTS = (
    create_surface_api,
    create_network_api,
    create_playground_api,
    create_table_api,
    create_physics_api,
    create_maze_api,
    create_clusters_api,
    create_borders_api,
    create_diffusion_api,
    create_gan_api,
    create_attention_api,
    create_labs_api,
)


def create_app() -> Flask:
    app = Flask(__name__, static_folder=WEB_CLIENT, static_url_path="")
    app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
    app.json.sort_keys = False  # settings are shown in the order in which they are written
    for create in PARTS:
        app.register_blueprint(create())

    @app.before_request
    def remember_turn():
        turns.begin(request.headers.get(turns.HEADER))

    @app.get("/")
    def web_client():
        return app.send_static_file("index.html")

    @app.errorhandler(SimulationError)
    def explain(error: SimulationError):
        return jsonify({"error": str(error)}), error.status

    return app


if __name__ == "__main__":
    options = ArgumentParser(description="The backend and web client of ML-ViSSim")
    options.add_argument("--port", type=int, default=5000, help="where the page is served")
    options.add_argument("--quiet", action="store_true", help="do not print every request")
    chosen = options.parse_args()
    if chosen.quiet:
        logging.getLogger("werkzeug").setLevel(logging.ERROR)
    create_app().run(host="127.0.0.1", port=chosen.port)
