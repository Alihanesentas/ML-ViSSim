"""Starts the Python backend of ML-ViSSim: `python app.py`."""

from argparse import ArgumentParser
from pathlib import Path

from flask import Flask, jsonify

from api.routes import create_api
from errors import SimulationError

WEB_CLIENT = Path(__file__).resolve().parent.parent / "WebFrontend"


def create_app() -> Flask:
    app = Flask(__name__, static_folder=WEB_CLIENT, static_url_path="")
    app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
    app.register_blueprint(create_api())

    @app.get("/")
    def web_client():
        return app.send_static_file("index.html")

    @app.errorhandler(SimulationError)
    def explain(error: SimulationError):
        return jsonify({"error": str(error)}), error.status

    return app


if __name__ == "__main__":
    options = ArgumentParser(description="The backend and web client of ML-ViSSim")
    options.add_argument("--port", type=int, default=5000, help="the Unity client expects 5000")
    create_app().run(host="127.0.0.1", port=options.parse_args().port)
