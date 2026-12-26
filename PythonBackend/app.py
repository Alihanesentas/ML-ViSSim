"""Starts the Python backend of ML-ViSSim: `python app.py`."""

from flask import Flask, jsonify

from api.routes import create_api
from errors import SimulationError


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
    app.register_blueprint(create_api())

    @app.errorhandler(SimulationError)
    def explain(error: SimulationError):
        return jsonify({"error": str(error)}), error.status

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5000)
