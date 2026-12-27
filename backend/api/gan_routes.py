"""The HTTP interface of the two rivals. A game goes on in short parts."""

from flask import Blueprint, jsonify

from api import requests as read
from api.diffusion_routes import shape_of
from core.packing import packed
from services.data.letters import MOST_LETTERS
from services.data.shapes import SHAPES
from services.gan.gan_service import GROUND, LOSSES, REACH, SHEET, Plan, moments
from services.gan.gan_trainings import Game, Games

DRAWN = ("made", "made_opinion", "real_opinion", "push", "sheet", "sheet_opinion", "ground")
MOST_FRAMES = 20  # in one answer, so that it stays small


def create_gan_api() -> Blueprint:
    api = Blueprint("gan", __name__)
    games = Games()

    @api.get("/gan_choices")
    def choices():
        lists = {"shape": {name: label for name, (label, _draw) in SHAPES.items()}, "loss": LOSSES}
        known = {
            key: [{"name": name, "label": label} for name, label in names.items()]
            for key, names in lists.items()
        }
        return jsonify(known | {"most_letters": MOST_LETTERS})

    @api.post("/begin_gan")
    def begin_gan():
        """The game with these settings, as far as it is. A new one has not begun to learn."""
        game = games.begin(_plan(read.json_body()))
        return jsonify(
            _progress(game, 0, 0)
            | {
                "real": packed(game.witness.real),
                "parts": game.witness.cover.parts,
                "dots": bool(game.plan.shape.dots),
                "floor": float(game.witness.judge.floor.mean()),
                "floor_worst": float(game.witness.judge.floor.max()),
                "grid": GROUND,
                "reach": REACH,
                "sheet_side": SHEET,
                "moments": len(moments(game.plan.steps)),
                "numbers": [game.plan.generator.count, game.plan.discriminator.count],
            }
        )

    @api.post("/train_gan")
    def train_gan():
        """Goes on with a game for a moment. The page asks again until it is done."""
        body = read.json_body()
        game = games.get(read.text(body, "id"))
        since = read.whole_number(body, "since", 0, 0, 10**6)
        frames = read.whole_number(body, "frames", 0, 0, 10**6)
        # A page that has fallen behind first gets what is there already.
        if frames >= len(game.frames):
            game.go_on()
        return jsonify(_progress(game, since, frames))

    return api


def _progress(game: Game, since: int, frames: int) -> dict:
    """How far it is, with the losses after the first `since` steps and what was seen since."""
    seen = game.frames[frames : frames + MOST_FRAMES]
    step = len(game.losses)
    return {
        "id": game.id,
        "state": game.state,
        # Whether there are more moments to fetch, also when the game is over.
        "more": len(game.frames) > frames + len(seen),
        "step": step,
        "steps": game.plan.steps,
        "since": since,
        "losses": game.losses[since:step],
        "frames": [{k: packed(v) if k in DRAWN else v for k, v in one.items()} for one in seen],
    }


def _plan(body: dict) -> Plan:
    def network(key: str) -> dict:
        return {
            f"{key}_layers": read.whole_number(body, f"{key}_layers", 3, 1, 5),
            f"{key}_neurons": read.whole_number(body, f"{key}_neurons", 48, 2, 128),
            f"{key}_rate": read.number(body, f"{key}_rate", 0.001, 1e-6, 1),
        }

    loss = read.one_of(body, "loss", "classic", LOSSES)
    return Plan(
        shape=shape_of(body, "heart", 0.03),
        loss=loss,
        noise=read.whole_number(body, "noise", 2, 2, 16),
        **network("g"),
        **network("d"),
        d_waves=read.whole_number(body, "d_waves", 1, 0, 4),
        d_steps=read.whole_number(body, "d_steps", 1, 1, 10),
        # It only counts where it is used, so that it does not start a new game.
        penalty=read.number(body, "penalty", 1, 0, 100) if loss == "wgan" else 1.0,
        momentum=read.number(body, "momentum", 0.5, 0, 0.99),
        steps=read.whole_number(body, "steps", 2000, 10, 10_000),
        batch=read.whole_number(body, "batch", 64, 8, 1024),
        seed=read.whole_number(body, "seed", 0, 0, 2**31 - 1),
    )
