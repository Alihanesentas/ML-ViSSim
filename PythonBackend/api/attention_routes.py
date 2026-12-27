"""The HTTP interface of the transformer. A training runs in the background and is watched."""

from base64 import b64encode

import numpy as np
from flask import Blueprint, jsonify, request

from api import requests as read
from api.routes import json_body
from errors import InvalidInput
from services.attention_jobs import AttentionJobs, Job
from services.attention_service import Plan
from services.sequence_tasks import TASKS, Text

MOST_LAYERS, MOST_HEADS, MOST_WIDTH = 4, 4, 64


def create_attention_api() -> Blueprint:
    api = Blueprint("attention", __name__)
    jobs = AttentionJobs()

    def named(body: dict) -> Job:
        return jobs.get(read.text(body, "id"))

    @api.get("/attention_choices")
    def choices():
        return jsonify(
            {
                "task": [
                    {"name": name, "label": task.label, "hint": task.hint}
                    for name, task in TASKS.items()
                ]
            }
        )

    @api.post("/train_attention")
    def train_attention():
        """Starts a training, or finds the one with the same settings."""
        return jsonify(jobs.start(_plan(json_body())).describe())

    @api.get("/attention_training")
    def attention_training():
        since = read.argument(request.args, "since", int, 0, 0, 10**6)
        return jsonify(named(request.args).describe(since))

    @api.post("/cancel_attention")
    def cancel_attention():
        job = named(json_body())
        job.cancel()
        return jsonify({"id": job.id, "state": job.state})

    @api.post("/read_attention")
    def read_attention():
        """What the network writes behind a sequence at every moment, and where it looks."""
        body = json_body()
        job = named(body)
        since = read.whole_number(body, "since", 0, 0, 1000)
        result = job.read(read.optional_text(body, "sequence"), _heads(body, job), since)
        for frame in result["frames"]:
            frame["chances"], frame["attention"] = map(
                _packed, (frame["chances"], frame["attention"])
            )
        return jsonify(result)

    @api.post("/heads_attention")
    def heads_attention():
        """Where every head looks at one moment, and what would be left without it."""
        body = json_body()
        return jsonify({"heads": named(body).heads(read.whole_number(body, "moment", 0, 0, 1000))})

    @api.post("/symbols_attention")
    def symbols_attention():
        """The symbols and places as points on their two main directions, at every moment."""
        job = named(json_body())
        return jsonify(job.course.map_of_symbols(list(job.networks)))

    return api


def _plan(body: dict) -> Plan:
    task = read.one_of(body, "task", "reverse", TASKS)
    text = task == "text"
    return Plan(
        task=task,
        length=read.whole_number(body, "length", 16 if text else 8, 3, Text.longest),
        # What a task does not use must not start another training.
        symbols=2 if text or task == "brackets" else read.whole_number(body, "symbols", 8, 2, 12),
        layers=read.whole_number(body, "layers", 1, 1, MOST_LAYERS),
        heads=read.whole_number(body, "heads", 2, 1, MOST_HEADS),
        width=read.whole_number(body, "width", 32, 4, MOST_WIDTH),
        network=read.flag(body, "network", False),
        positions=read.flag(body, "positions", True),
        rate=read.number(body, "rate", 0.003, 1e-6, 1),
        steps=read.whole_number(body, "steps", 300, 10, 10_000),
        seed=read.whole_number(body, "seed", 0, 0, 2**31 - 1),
        text=read.optional_text(body, "text") if text else "",
    )


def _heads(body: dict, job: Job) -> np.ndarray:
    """1 for every head that is on, 0 for the ones listed in `off` as [layer, head]."""
    plan, off = job.course.plan, body.get("off") or []
    on = np.ones((plan.layers, plan.heads))
    if not isinstance(off, list):
        raise InvalidInput("off must be a list of [layer, head]")
    for pair in off:
        good = isinstance(pair, list) and len(pair) == 2 and all(type(n) is int for n in pair)
        if not good or not (0 <= pair[0] < plan.layers and 0 <= pair[1] < plan.heads):
            raise InvalidInput("off must be a list of [layer, head], both counted from 0")
        on[tuple(pair)] = 0
    return on


def _packed(numbers: np.ndarray) -> str:
    """Many numbers as text: base64 of their 4-byte form, lowest byte first."""
    return b64encode(numbers.astype("<f4").tobytes()).decode()
