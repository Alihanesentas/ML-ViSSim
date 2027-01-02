"""Records what the other slides of the introduction play: small runs of the lab's own methods.

cd backend && python -m tests.unit.record_slides

`test_slides_data.py` calculates them again. The sine of the lab itself is in record_intro.py.
"""

import json
import sys
from base64 import b64decode, b64encode
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2]))

from labs import dimensions
from labs.ants import places
from labs.ants import shortest as shortest_tour
from models.own_activation import activation_of
from services.clusters.cluster_service import MOST_GROUPS, ClusterService, Search
from services.clusters.cluster_steps import first_centres
from services.data.cluster_data import Cloud
from services.data.plane_data import Points, make_points
from services.networks.training_service import Net, Plan, walk
from services.playground import fair_test
from services.playground.own_data import Rows
from services.playground.ready_models import predicted
from tests.unit import record_intro

BACKEND = Path(__file__).parents[2]
FOLDER = BACKEND.parent / "frontend" / "assets" / "intro"

# The network: shape of the data, noise of the points, hidden layers, learning rate, epochs
NETWORKS = {
    "spirals": (0.03, (16, 16), 0.01, 300),
    "circles": (0.10, (8,), 0.02, 120),
    "squares": (0.06, (8, 8), 0.01, 120),
}
ROWS, FRAMES = 300, 60
MOST_NEURONS = 16  # in each of two layers
DIGITS, NEIGHBOURS, MAP_STEPS, VOTES = 500, 12, 240, 15


def small(values, most: float) -> str:
    """Numbers between -most and most as two bytes each, which is finer than any screen."""
    scaled = np.round(np.clip(np.asarray(values, float) / most, -1, 1) * 32767)
    return b64encode(scaled.astype("<i2").tobytes()).decode()


def packed(values) -> dict:
    """Many numbers with the largest of them, which gives them their size back."""
    most = float(np.abs(values).max())
    return {"most": round(most, 5), "values": small(values, round(most, 5))}


def frames_of(last: int, count: int) -> list[int]:
    """More of them at the beginning, where most happens."""
    return sorted({round(last * (k / (count - 1)) ** 1.6) for k in range(count)})


def network() -> dict:
    found = {}
    for shape, (noise, layers, rate, epochs) in NETWORKS.items():
        seen, new = (rows_of(shape, rows, noise, k) for k, rows in enumerate((ROWS, 1000)))
        plan = Plan(layers=layers, rate=rate, epochs=epochs)
        net = Net(plan.layers, activation_of(plan.activation))
        path, *_ = walk(net, plan, seen)
        kept = frames_of(epochs, FRAMES)
        right = [
            float(((net.outputs(path[k], new.x)[-1][:, 0] > 0) == (new.y == 1)).mean())
            for k in kept
        ]
        found[shape] = {
            "sizes": [2, *layers, 1],
            "epochs": kept,
            "right": np.round(right, 4).tolist(),
            "x": seen.x.tolist(),
            "y": seen.y.astype(int).tolist(),
            "path": packed(path[kept]),
            # What the page needs to go on with it: js/intro/live/network.js
            "rate": rate,
            "batch": plan.batch,
            "loss": [round(float(net.loss(path[k], seen)), 5) for k in kept],
            "valid": [round(float(net.loss(path[k], new)), 5) for k in kept],
            "new": {"x": packed(new.x), "y": "".join(str(int(one)) for one in new.y)},
        }
    return found


def rows_of(shape: str, rows: int, noise: float, seed: int) -> Points:
    """Points with three digits, so that the page trains on the same numbers."""
    made = make_points(shape, rows, noise, 0, seed)
    return Points(made.x.round(3), made.y)


def draws(seed: int = 0) -> dict:
    """The random numbers of NumPy with which a network of any size begins its training.

    The weights take one normal number after the other, whatever the size of the layers. Most of
    them cost one step of the generator, and those in `more` a few more.
    """
    rng, count = np.random.default_rng(seed), 2 * MOST_NEURONS + MOST_NEURONS**2 + MOST_NEURONS
    begin = rng.bit_generator.state["state"]
    normals, more, other = [], [], np.random.default_rng(seed).bit_generator
    for k in range(count):
        normals.append(rng.normal())
        steps = 0
        while other.state["state"] != rng.bit_generator.state["state"]:
            other.advance(1)
            steps += 1
        if steps > 1:
            more.append([k, steps - 1])
    return {
        "state": str(begin["state"]),
        "inc": str(begin["inc"]),
        "normals": b64encode(np.array(normals, "<f8").tobytes()).decode(),
        "more": more,
    }


def cloud() -> Cloud:
    """Two moons beside a round and a long group."""
    rng, n = np.random.default_rng(4), 130
    turn = np.pi * (np.arange(2 * n) % n + rng.random(2 * n)) / n
    side = np.repeat([1, -1], n)
    moons = np.stack([side * (np.cos(turn) - 0.5), side * (np.sin(turn) - 0.25)], axis=1)
    moons = moons * 0.66 + rng.normal(size=moons.shape) * 0.04 + [-0.15, 0.25]
    round_one = rng.normal(size=(90, 2)) * 0.13 + [1.2, 1.15]
    along = rng.uniform(-1, 1, (110, 1)) * [0.85, 0.3]
    long_one = along + rng.normal(size=(110, 2)) * 0.055 + [-0.55, -1.12]
    x = np.concatenate([moons, round_one, long_one]).round(3)
    made = np.repeat([0, 1, 2, 3], [n, n, 90, 110])
    return Cloud(x, made, 1.8)


def clusters() -> dict:
    points, service = cloud(), ClusterService()
    means, mixture, density = (
        service.find(points, Search(groups=4, seed=6, near=0.13, enough=5, method=method))
        for method in ("means", "mixture", "density")
    )
    return {
        "points": points.x.tolist(),
        "made": points.made.tolist(),
        # k-means++ chooses one after the other: the first k of these are its start for k groups.
        "starts": first_centres(points.x, MOST_GROUPS, "spread", 6).tolist(),
        "means": [
            {"centres": np.round(one["centres"], 3).tolist(), "did": one["did"]}
            for one in means["frames"]
        ],
        "mixture": [
            {name: np.round(one[name], 4).tolist() for name in ("centres", "spreads", "shares")}
            for one in mixture["frames"][:: max(1, len(mixture["frames"]) // 40)]
        ],
        "density": {
            "near": 0.13,
            "enough": 5,
            "events": [[one[0], one[2]] for one in density["events"]],
            "groups": density["groups"],
        },
    }


def apart(places, digit) -> float:
    """How many of the five nearest neighbours show another digit."""
    far = np.linalg.norm(places[:, None] - places[None], axis=2)
    near = np.argsort(far, axis=1)[:, 1:6]
    return float((digit[near] != digit[:, None]).mean())


def misnamed(x, digit, most: int) -> list[float]:
    """For 1 to `most` neighbours: the share of digits that the vote of the nearest misses."""
    far = dimensions.squares(x)
    np.fill_diagonal(far, np.inf)
    near = digit[np.argsort(far, axis=1, kind="stable")[:, :most]]
    found = []
    for k in range(1, most + 1):
        votes = (near[:, :k, None] == np.arange(10)).sum(axis=1)
        # Of two with as many votes the one wins that has the nearest digit.
        first = [
            next(one for one in row if many[one] == many.max())
            for row, many in zip(near[:, :k], votes, strict=True)
        ]
        found.append(round(float((np.array(first) != digit).mean()), 4))
    return found


def digits() -> dict:
    """Handwritten digits of 64 pixels: the two main directions, and then UMAP from there."""
    kept = np.load(BACKEND / "services" / "data" / "digits.npz")
    pixels, digit = kept["dots"][:DIGITS], kept["digit"][:DIGITS]
    x = pixels / 16.0
    mean = x.mean(axis=0)
    x = x - mean
    ways = dimensions.main_directions(x)
    places = x @ ways
    a, b = dimensions.fall(0.1)
    tied = dimensions.ties(x, NEIGHBOURS)
    shown, frames = set(frames_of(MAP_STEPS, 48)), []
    begin = places / places.std(axis=0).max() * 2
    for k, y, _near, _push in dimensions.settle(tied, begin, a, b, MAP_STEPS):
        if k in shown:
            frames.append(y)
    return {
        "digit": "".join(map(str, digit)),
        # Two pixels in a byte: of their 17 heights the highest counts as the one below.
        "pixels": b64encode(_pairs(np.minimum(pixels, 15).ravel())).decode(),
        "full": b64encode(np.packbits(pixels == 16).tobytes()).decode(),
        # With these a row that is drawn on the slide finds its place: scale * (x - mean) @ ways.
        "mean": packed(mean),
        "ways": packed(ways.T),
        "scale": round(float(2 / places.std(axis=0).max()), 6),
        "wrong": misnamed(pixels / 16.0, digit, VOTES),
        "steps": sorted(shown),
        "path": packed(np.array(frames)),
        "apart": [round(apart(one, digit), 4) for one in frames],
    }


# The other three go through the interface of the backend, as the pages of these simulations do.
HEART, WALK = {"shape": "heart"}, {"kind": "ddim", "walk_steps": 40, "points": 800}
BERLIN = {"method": "system", "map": "berlin"}
SPRING = {
    "text": "u'' + 0.6u' + 4u = 0\nu(0) = 1\nu'(0) = 0",
    "columns": [{"name": "t", "low": 0, "high": 6}],
    "data": {"count": 12, "noise": 0.05, "seed": 0, "until": 3.5, "gap": [1.2, 2.2]},
    "network": {"neurons": 12, "layers": 1, "seed": 0, "steps": 400, "algorithm": "L-BFGS"},
}


def post(path, **body) -> dict:
    from app import create_app

    post.client = getattr(post, "client", None) or create_app().test_client()
    answer = post.client.post(path, json=body)
    assert answer.status_code == 200, answer.get_json()
    return answer.get_json()


def floats(text) -> np.ndarray:
    return np.frombuffer(b64decode(text), dtype="<f4")


def spring() -> dict:
    """The same network with and without the equation, and its error after the last measurement."""
    run = post("/compare_physics", **SPRING)
    ((_name, rows),) = run["seen"].items()
    methods = {one["name"]: one for one in run["methods"]}
    both, count = ("plain", "physics"), len(run["frames"])
    return {
        "steps": run["frames"],
        "t": np.round(run["axes"][0]["values"], 3).tolist(),
        "truth": np.round(run["truth"], 4).tolist(),
        "seen": [np.round(rows["t"], 4).tolist(), np.round(rows["value"], 4).tolist()],
        "until": SPRING["data"]["until"],
        "guesses": {
            name: packed(floats(methods[name]["guess"]).reshape(count, -1)) for name in both
        },
        "off": {name: [round(at["truth"][2], 4) for at in methods[name]["off"]] for name in both},
    }


def noise() -> dict:
    """Points on their way from noise to a shape, one frame for every step of the network."""
    job = post("/begin_diffusion", **HEART)
    while job["state"] == "learning":
        job = post("/train_diffusion", id=job["id"])
    walk = post("/walk_diffusion", id=job["id"], moment=len(job["moments"]) - 1, **WALK)
    return {
        "count": WALK["points"],
        "kept": np.round(walk["kept"], 4).tolist(),
        "trained": job["steps"],
        "path": packed(floats(walk["path"])),
    }


def ants() -> dict:
    """An ant colony on 52 places in Berlin: the pheromone on the ways, and the best tour so far."""
    run = post("/run_lab/ants", **BERLIN)
    layers = run["layers"]
    drawn = layers[run["frames"][0]["layers"][-1]]["at"]
    number = {tuple(city): k for k, city in enumerate(drawn)}
    frames = []
    for frame in run["frames"]:
        parts = [layers[k] for k in frame["layers"]]
        if len(parts) < 4 or parts[2]["kind"] != "lines":
            continue  # half a walk
        scent, _round, best, _cities = parts
        ways = zip(scent["paths"], scent["width"], scent["alpha"], strict=True)
        frames.append(
            {
                "tours": int(frame["scores"][1][0]),
                "longer": frame["scores"][0][0],
                "scent": [
                    [number[tuple(a)], number[tuple(b)], wide, round(strong, 2)]
                    for (a, b), wide, strong in ways
                ],
                "tour": [number[tuple(city)] for city in best["paths"][0]],
            }
        )
    # The places as the lab has them. With rounded ones the ants of the page soon choose other ways.
    cities = places(BERLIN["map"], len(drawn), 0, [])
    shortest, _tour = shortest_tour(tuple(map(tuple, cities)))
    return {
        "cities": cities.tolist(),
        "box": run["frames"][0]["box"],
        "shortest": round(shortest, 9),
        "frames": frames,
    }


# The comparison: which ready models the page calculates itself, and with which settings it begins.
SETTINGS = {
    "polynomial": {"degree": 8},
    "neighbours": {"n_neighbors": 5},
    "tree": {"max_depth": None},
    "linear": {},
    "guess": {},
}
COUNTS = (96, 48, 24)


def known_rows() -> Rows:
    """The rows of the sine that are not held back for the test at the very end."""
    x, y = record_intro.tables()["clean"]
    _held, rest = record_intro.held_back(record_intro.ROWS, record_intro.TEST, 0)
    return Rows({"x": x}, y).take(np.sort(rest))


def order_of(count: int) -> list[int]:
    """How `fair_test.splits` shuffles so many rows before it deals them out to the folds."""
    test = fair_test.Test(folds=count, rounds=1)
    return [int(new[0]) for _seen, new in fair_test.splits(np.linspace(0, 2, count), test)]


def said_by(name: str, given: dict, rows: Rows, cut, split: int = 0) -> np.ndarray:
    """What a ready model with these settings says at every row, after it has learned from some."""
    seen, _new = cut
    x = fair_test.scaled(rows, seen).columns["x"][:, None]
    shift, size = rows.y[seen].mean(), rows.y[seen].std() or 1
    y = (rows.y - shift) / size
    return predicted(name, given, False, split, x[seen], y[seen], x) * size + shift


def error_with(name: str, given: dict, rows: Rows, cut, split: int = 0) -> tuple[float, float]:
    """The error of such a model on the rows it has learned from, and on the others."""
    seen, new = cut
    p = said_by(name, given, rows, cut, split)
    return tuple(fair_test.error_of(p[some], rows.y[some], False) for some in (seen, new))


def rivals() -> dict:
    """What the page needs to hold back the same rows as the lab: how they are shuffled."""
    return {"orders": {str(count): order_of(count) for count in COUNTS}}


def _pairs(values: np.ndarray) -> bytes:
    return (values[::2] * 16 + values[1::2]).astype(np.uint8).tobytes()


HERE = {"network": network, "draws": draws, "clusters": clusters, "digits": digits}
PARTS = HERE | {"spring": spring, "noise": noise, "ants": ants, "rivals": rivals}


def main(names):
    FOLDER.mkdir(exist_ok=True)
    for name in names or PARTS:
        text = json.dumps(PARTS[name](), separators=(",", ":"), ensure_ascii=False)
        (FOLDER / f"{name}.json").write_text(text + "\n", "utf-8")
        print(name, len(text))


if __name__ == "__main__":
    main(sys.argv[1:])
