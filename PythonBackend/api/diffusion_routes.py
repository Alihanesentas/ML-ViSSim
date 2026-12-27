"""The HTTP interface of the diffusion model. A training goes on in short parts."""

from base64 import b64encode

import numpy as np
from flask import Blueprint, jsonify

from api import requests as read
from api.routes import json_body
from errors import InvalidInput
from services.diffusion_service import (
    GRID,
    REACH,
    SCHEDULES,
    WALKS,
    Plan,
    Walk,
    add_noise,
    kept,
)
from services.diffusion_trainings import DiffusionTrainings, Training
from services.letters import MOST_LETTERS
from services.shapes import SHAPES, Shape

MOST_STROKES, MOST_CORNERS, EDGE = 200, 3000, 2.6
MOST_NOISE_STEPS, MOST_POINTS = 200, 2000


def create_diffusion_api() -> Blueprint:
    api = Blueprint("diffusion", __name__)
    trainings = DiffusionTrainings()

    def named(body: dict) -> Training:
        return trainings.get(read.text(body, "id"))

    @api.get("/diffusion_choices")
    def choices():
        lists = {
            "shape": {name: label for name, (label, _draw) in SHAPES.items()},
            "schedule": SCHEDULES,
            "kind": {name: label for name, (label, _share) in WALKS.items()},
        }
        known = {
            key: [{"name": name, "label": label} for name, label in names.items()]
            for key, names in lists.items()
        }
        return jsonify(known | {"most_letters": MOST_LETTERS})

    @api.post("/begin_diffusion")
    def begin_diffusion():
        """The training with these settings, as far as it is. A new one has not learned yet."""
        return jsonify(trainings.begin(_plan(json_body())).describe())

    @api.post("/train_diffusion")
    def train_diffusion():
        """Goes on with a training for a moment. The page asks again until it is done."""
        body = json_body()
        training, since = named(body), read.whole_number(body, "since", 0, 0, 10**6)
        training.go_on()
        return jsonify(training.describe(since))

    @api.post("/noise_diffusion")
    def noise_diffusion():
        """The real points of a training, and their way into the noise."""
        body = json_body()
        plan = named(body).plan
        path = add_noise(plan, read.whole_number(body, "points", 1000, 10, MOST_POINTS))
        return jsonify(
            {
                "levels": list(range(plan.noise_steps + 1)),
                "kept": kept(plan.schedule, plan.noise_steps).tolist(),
                "points": path.shape[1],
                "path": packed(path),
            }
        )

    @api.post("/walk_diffusion")
    def walk_diffusion():
        """Points on their way from noise to the shape, and how far they are from real ones."""
        body = json_body()
        training, moment = named(body), read.whole_number(body, "moment", 0, 0, 100)
        walk = Walk(
            kind=read.one_of(body, "kind", "ddim", WALKS),
            steps=_walk_steps(body),
            points=read.whole_number(body, "points", 1000, 10, MOST_POINTS),
            seed=read.whole_number(body, "walk_seed", 1, 0, 2**31 - 1),
        )
        result = trainings.walk(training, moment, walk)
        lists = {key: result[key].tolist() for key in ("levels", "kept")}
        return jsonify(result | lists | {"points": walk.points, "path": packed(result["path"])})

    @api.post("/arrows_diffusion")
    def arrows_diffusion():
        """The noise the network sees at every place of a grid, for every step of a walk."""
        body = json_body()
        training, moment = named(body), read.whole_number(body, "moment", 0, 0, 100)
        noise = trainings.arrows(training, moment, _walk_steps(body))
        return jsonify({"grid": GRID, "reach": REACH, "noise": packed(noise)})

    return api


def _walk_steps(body: dict) -> int:
    """A walk cannot have more steps than noise was added in; then it has just as many."""
    return read.whole_number(body, "walk_steps", 100, 1, MOST_NOISE_STEPS)


def _plan(body: dict) -> Plan:
    return Plan(
        shape=shape_of(body, "spiral", 0.02),
        rows=read.whole_number(body, "rows", 4000, 5, 10_000),
        data_seed=read.whole_number(body, "data_seed", 0, 0, 2**31 - 1),
        schedule=read.one_of(body, "schedule", "linear", SCHEDULES),
        noise_steps=read.whole_number(body, "noise_steps", 100, 5, MOST_NOISE_STEPS),
        layers=read.whole_number(body, "layers", 3, 1, 6),
        neurons=read.whole_number(body, "neurons", 64, 2, 256),
        waves=read.whole_number(body, "waves", 3, 0, 5),
        steps=read.whole_number(body, "steps", 3000, 10, 20_000),
        batch=read.whole_number(body, "batch", 256, 8, 1024),
        rate=read.number(body, "rate", 0.01, 1e-6, 1),
        seed=read.whole_number(body, "seed", 0, 0, 2**31 - 1),
    )


def shape_of(body: dict, usual: str, thickness: float) -> Shape:
    """The shape that was asked for."""
    name = read.one_of(body, "shape", usual, SHAPES)
    # Text and drawing only count where they are used, so that they do not start a training.
    return Shape(
        name=name,
        text=read.optional_text(body, "text").strip().upper() if name == "text" else "",
        drawing=_drawing(body) if name == "drawing" else (),
        noise=read.number(body, "thickness", thickness, 0, 0.5),
    )


def _drawing(body: dict) -> tuple:
    strokes = body.get("drawing")
    if not isinstance(strokes, list) or not 1 <= len(strokes) <= MOST_STROKES:
        raise InvalidInput(f"drawing must be a list of 1 to {MOST_STROKES} strokes")
    if not all(isinstance(stroke, list) and stroke for stroke in strokes):
        raise InvalidInput("every stroke of drawing must be a list of points")
    if sum(map(len, strokes)) > MOST_CORNERS:
        raise InvalidInput(f"drawing must hold no more than {MOST_CORNERS} points")
    points = [[read.point({"drawing": p}, "drawing") for p in stroke] for stroke in strokes]
    if max(np.abs(stroke).max() for stroke in points) > EDGE:
        raise InvalidInput(f"drawing must stay between -{EDGE} and {EDGE}")
    return tuple(tuple(map(tuple, np.array(stroke).tolist())) for stroke in points)


def packed(numbers: np.ndarray) -> str:
    """Many numbers as text: base64 of their 4-byte form, lowest byte first."""
    return b64encode(numbers.astype("<f4").tobytes()).decode()
