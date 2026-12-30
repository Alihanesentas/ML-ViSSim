"""Records what the slides of the web client play: answers of the backend, made smaller.

cd backend && python -m tests.unit.record_slides

`test_slides_page.py` checks the files. The optimizers of the first slide are not here: the page
calculates them itself.
"""

import json
import sys
from base64 import b64decode, b64encode
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2]))

from app import WEB_CLIENT, create_app

FOLDER = WEB_CLIENT / "assets" / "slides"

# The same settings as in the examples of the pages, so that a click leads to the same picture.
SPIRALS = {
    "shape": "spirals", "rows": 400, "noise": 0.03, "layers": [16, 16, 16], "rate": 0.005,
    "epochs": 400,
}  # fmt: skip
BUTTERFLY = {"shape": "butterfly"}
WALK = {"kind": "ddim", "walk_steps": 40, "points": 500}
BERLIN = {"method": "system", "map": "berlin"}
SPRING = {
    "text": "u'' + 0.6u' + 4u = 0\nu(0) = 1\nu'(0) = 0",
    "columns": [{"name": "t", "low": 0, "high": 6}],
    "data": {"count": 12, "noise": 0.05, "seed": 0, "until": 3.5, "gap": [1.2, 2.2]},
    "network": {"neurons": 12, "layers": 1, "seed": 0, "steps": 400, "algorithm": "L-BFGS"},
}
OWN = {
    "formula": "h[i] = tanh(a[i]*x + b[i])\nsum(i, 1, 3, v[i]*h[i]) + c",
    "loss": "(p - y)^2 / 2",
    "weights": {
        "v1": 1, "a1": 0.7, "b1": 1, "v2": -0.8, "a2": 1.2, "b2": -1, "v3": 0.5, "a3": -0.6,
        "b3": 0.3, "c": 0,
    },
    "data": {"formula": "sin(1.5 x)", "features": 1, "noise": 0.1, "rows": 200},
    "walkers": [
        {"algorithm": "Adam", "settings": {"learning_rate": 0.05}},
        {"algorithm": "LBFGS", "settings": {}},
    ],
    "steps": 600,
}  # fmt: skip


def floats(text):
    return np.frombuffer(b64decode(text), dtype="<f4")


def short(values, digits=3):
    return np.round(np.asarray(values, dtype=float), digits).tolist()


def small(values, most):
    """Numbers between -most and most as two bytes each, which is finer than any screen."""
    scaled = np.round(np.clip(np.asarray(values) / most, -1, 1) * 32767)
    return b64encode(scaled.astype("<i2").tobytes()).decode()


def fold(post):
    run = post("/train_network", **SPIRALS)
    last = run["frames"][-1]
    return {
        "activation": "tanh",
        "features": ["x1", "x2"],
        "sizes": [2, *SPIRALS["layers"], 1],
        "reach": run["reach"],
        "epochs": SPIRALS["epochs"],
        "right": run["history"]["right_unseen"][-1],
        "folds": [
            {"shown": one["shown"], "directions": short(one["directions"], 4)}
            for one in run["folds"]
        ],
        "points": {"x": short(run["points"]["x"]), "y": run["points"]["y"]},
        "frame": {"weights": last["weights"], "shifts": last["shifts"]},
    }


def noise(post):
    job = post("/begin_diffusion", **BUTTERFLY)
    while job["state"] == "learning":
        job = post("/train_diffusion", id=job["id"])
    walk = post("/walk_diffusion", id=job["id"], moment=len(job["moments"]) - 1, **WALK)
    path = floats(walk["path"])
    most = float(np.abs(path).max())
    return {
        "count": WALK["points"],
        "levels": walk["levels"],
        "kept": short(walk["kept"], 4),
        "most": 100,
        "trained": job["steps"],
        "reach": round(most, 4),
        "path": small(path, most),
    }


def ants(post):
    run = post("/run_lab/ants", **BERLIN)
    layers = run["layers"]
    cities = layers[run["frames"][0]["layers"][-1]]["at"]
    number = {tuple(city): k for k, city in enumerate(cities)}
    frames = []
    for frame in run["frames"]:
        parts = [layers[k] for k in frame["layers"]]
        if len(parts) < 4 or parts[2]["kind"] != "lines":
            continue  # half a walk
        scent, _round, best, _cities = parts
        frames.append(
            {
                "tours": int(frame["scores"][1][0]),
                "longer": frame["scores"][0][0],
                "scent": [
                    [number[tuple(a)], number[tuple(b)], wide, round(strong, 2)]
                    for (a, b), wide, strong in zip(
                        scent["paths"], scent["width"], scent["alpha"], strict=True
                    )
                ],
                "tour": [number[tuple(city)] for city in best["paths"][0]],
            }
        )
    return {"cities": cities, "box": run["frames"][0]["box"], "frames": frames}


def spring(post):
    run = post("/compare_physics", **SPRING)
    ((_name, rows),) = run["seen"].items()
    return {
        "steps": run["frames"],
        "t": short(run["axes"][0]["values"]),
        "truth": short(run["truth"], 4),
        "seen": {"t": short(rows["t"], 4), "u": short(rows["value"], 4)},
        "gap": SPRING["data"]["gap"],
        "until": SPRING["data"]["until"],
        "guesses": {
            one["name"]: short(floats(one["guess"]).reshape(len(run["frames"]), -1), 3)
            for one in run["methods"]
            if one["name"] in ("plain", "physics")
        },
        "off": {
            one["name"]: [short(at["truth"], 5) for at in one["off"]]
            for one in run["methods"]
            if one["name"] in ("plain", "physics")
        },
    }


def own(post):
    run = post("/run_playground", **OWN)
    names, steps = run["learned"], sorted({*range(0, 60, 2), *range(60, 601, 9), 600})
    told = []
    for one, name in zip(run["runs"], ("Adam", "L-BFGS"), strict=True):
        path = floats(one["path"]).reshape(-1, len(names))
        last = len(path) - 1
        kept = [min(step, last) for step in steps]
        told.append(
            {
                "name": name,
                "last": last,
                "weights": short(path[kept], 4),
                "cost": short(np.array(one["cost"])[kept], 5),
                "new": one["good"],
            }
        )
    return {
        "names": names,
        "steps": steps,
        "seen": {"x": short(run["seen"]["columns"]["x"]), "y": short(run["seen"]["y"])},
        "new": {"x": short(run["new"]["columns"]["x"]), "y": short(run["new"]["y"])},
        "runs": told,
    }


PARTS = {"fold": fold, "noise": noise, "ants": ants, "spring": spring, "own": own}


def main():
    client = create_app().test_client()

    def post(path, **body):
        answer = client.post(path, json=body)
        assert answer.status_code == 200, answer.get_json()
        return answer.get_json()

    FOLDER.mkdir(exist_ok=True)
    for name, record in PARTS.items():
        text = json.dumps(record(post), separators=(",", ":"), ensure_ascii=False)
        (FOLDER / f"{name}.json").write_text(text + "\n", "utf-8")
        print(name, len(text))


if __name__ == "__main__":
    main()
