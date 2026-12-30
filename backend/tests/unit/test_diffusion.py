"""The diffusion model: right slopes, the known formulas, and samples as good as real points."""

import subprocess
import sys
from base64 import b64decode
from pathlib import Path

import numpy as np
import pytest

from app import create_app
from core.packing import packed, unpacked
from models.denoiser import Denoiser
from models.layers import Adam
from services.data.distance_service import SIDES, Judge
from services.data.letters import LETTERS
from services.data.shapes import SHAPES, SIZE, WIDE, Shape
from services.diffusion.diffusion_service import (
    SCHEDULES,
    Exam,
    Plan,
    Walk,
    add_noise,
    arrows,
    best_noise,
    grid,
    kept,
    levels,
    moments,
    prepare,
    seen_by,
    take_noise_away,
    train,
)
from services.diffusion.diffusion_trainings import Training

QUICK = {"neurons": 64, "steps": 1500, "noise_steps": 50}


def trained(plan):
    """The networks kept on the way, each with its step, and the loss of every step."""
    steps = list(train(plan))
    networks = [(step, network) for step, _loss, network in steps if network is not None]
    return networks, [loss for _step, loss, _network in steps[1:]]


@pytest.mark.parametrize("waves", [0, 2])
def test_backpropagation_agrees_with_the_loss(waves):
    net, rng = Denoiser((5, 4), waves), np.random.default_rng(3)
    x, noise, time = rng.normal(size=(30, 2)), rng.normal(size=(30, 2)), rng.random(30)
    w = net.begin(rng, float) + 0.3 * rng.normal(size=net.count)
    loss, slope = net.slope(w, x, time, noise)

    def error(numbers):
        return ((net.noise(numbers, x, time) - noise) ** 2).mean()

    assert loss == pytest.approx(error(w), rel=1e-14)
    step = 1e-5 * np.eye(net.count)
    measured = [(error(w + s) - error(w - s)) / 2e-5 for s in step]
    assert slope == pytest.approx(np.array(measured), abs=1e-8)


def test_the_network_against_plain_loops():
    net, rng = Denoiser((3,), 1), np.random.default_rng(0)
    w = net.begin(rng, float) + rng.normal(size=net.count)
    (into, shift), (out, last) = net.parts(w)
    x, t = np.array([0.3, -0.8]), 0.4
    waves = [np.pi / 2 * 2**k * t for k in range(6)]
    given = [*x, *np.sin(waves), *np.cos(waves), *np.sin(1.5 * x), *np.cos(1.5 * x)]
    answer = list(last)
    for j in range(3):
        z = shift[j] + sum(given[i] * into[i, j] for i in range(len(given)))
        for k in range(2):
            answer[k] += z / (1 + np.exp(-z)) * out[j, k]
    assert net.noise(w, x[None], np.array([t]))[0] == pytest.approx(answer, rel=1e-12)


def test_the_steps_of_adam_by_hand():
    adam = Adam(np.array([1.0, 2.0]))
    adam.step(np.array([0.5, -4.0]), 0.1)
    # The first step is as long as the rate, whatever the slope.
    assert adam.numbers == pytest.approx([0.9, 2.1], abs=1e-8)
    assert adam.mean == pytest.approx([1 - 0.1 * 9 / 11, 2 + 0.1 * 9 / 11], abs=1e-8)
    adam.step(np.array([1.0, -4.0]), 0.1)
    speed = (0.9 * 0.05 + 0.1) / (1 - 0.81)
    size = (0.999 * 0.00025 + 0.001) / (1 - 0.999**2)
    assert adam.numbers[0] == pytest.approx(0.9 - 0.1 * speed / np.sqrt(size), abs=1e-7)


def test_the_noise_schedules():
    left = kept("linear", 1000)
    # The numbers of Ho et al.: from 0.0001 to 0.02 in 1000 steps.
    lost = [1e-4 + (0.02 - 1e-4) * k / 999 for k in range(1000)]
    assert left[1:4] == pytest.approx(
        [1 - lost[0], (1 - lost[0]) * (1 - lost[1]), np.prod([1 - b for b in lost[:3]])], rel=1e-12
    )
    assert left[1000] == pytest.approx(4.036e-5, rel=1e-3)
    assert kept("cosine", 100)[50] == pytest.approx(0.4938, abs=1e-3)
    for name in SCHEDULES:
        for steps in (5, 37, 200):
            left = kept(name, steps)
            assert left[0] == 1 and left.size == steps + 1
            assert (np.diff(left) < 0).all() and 0 < left[-1] < 2e-3


def test_noise_is_added_as_the_formula_says():
    plan = Plan(rows=40_000, noise_steps=20)
    path, left = add_noise(plan, 40_000), kept("linear", 20)
    assert path[0] == pytest.approx(plan.points())
    for t in (1, 10, 20):
        noise = (path[t] - np.sqrt(left[t]) * path[0]) / np.sqrt(1 - left[t])
        assert noise.mean(axis=0) == pytest.approx([0, 0], abs=0.02)
        assert np.cov(noise.T) == pytest.approx(np.eye(2), abs=0.03)
        assert np.corrcoef(noise[:, 0], path[0][:, 0])[0, 1] == pytest.approx(0, abs=0.02)


def test_the_best_answer_against_plain_loops():
    rng = np.random.default_rng(1)
    data, x, left = rng.normal(size=(7, 2)), rng.normal(size=(5, 2)), rng.uniform(0.1, 0.9, 5)
    for row, a, answer in zip(x, left, best_noise(x, left, data), strict=True):
        chance = [np.exp(-((row - np.sqrt(a) * d) ** 2).sum() / 2 / (1 - a)) for d in data]
        noises = [(row - np.sqrt(a) * d) / np.sqrt(1 - a) for d in data]
        mean = sum(c * n for c, n in zip(chance, noises, strict=True)) / sum(chance)
        assert answer == pytest.approx(mean, abs=1e-5)


@pytest.mark.parametrize("steps", [40, 7])
def test_walks_through_a_cloud_with_a_known_answer(steps):
    """If the real points are normal with size s, everything can be worked out on paper."""
    size, left, stands = 0.5, kept("linear", 40), levels(40, steps)

    def exact(x, t):
        return np.sqrt(1 - left[t]) * x / (left[t] * size**2 + 1 - left[t])

    path = take_noise_away(exact, left, Walk("ddim", steps, 50, 4), 1e9)
    assert path.shape == (steps + 1, 50, 2)
    factor = 1.0
    for t, after in zip(stands, stands[1:], strict=False):
        noise = np.sqrt(1 - left[t]) / (left[t] * size**2 + 1 - left[t])
        clean = (1 - np.sqrt(1 - left[t]) * noise) / np.sqrt(left[t])
        factor *= np.sqrt(left[after]) * clean + np.sqrt(1 - left[after]) * noise
    assert path[-1] == pytest.approx(factor * path[0], rel=1e-9)
    # DDPM draws every step from the normal distribution of x[after] given x[t] and the guess.
    path = take_noise_away(exact, left, Walk("ddpm", steps, 40_000, 4), 1e9)
    spread = 1.0
    for t, after in zip(stands, stands[1:], strict=False):
        a, b = left[t], left[after]
        shrink = a / b
        clean = (1 - (1 - a) / (a * size**2 + 1 - a)) / np.sqrt(a)
        pull = np.sqrt(b) * (1 - shrink) / (1 - a) * clean + np.sqrt(shrink) * (1 - b) / (1 - a)
        spread = pull**2 * spread + (1 - b) / (1 - a) * (1 - shrink)
    assert path[-1].var() == pytest.approx(spread, rel=0.02)


def test_more_ddim_steps_come_closer_to_the_real_size():
    left = kept("linear", 200)

    def exact(x, t):
        return np.sqrt(1 - left[t]) * x / (left[t] * 0.25 + 1 - left[t])

    ends = [take_noise_away(exact, left, Walk("ddim", n, 100, 0), 1e9) for n in (10, 50, 200)]
    wrong = [abs((end[-1] / end[0]).mean() - 0.5) for end in ends]
    assert wrong[0] > wrong[1] > wrong[2] and wrong[2] < 0.03


@pytest.mark.parametrize("kind", ["ddim", "ddpm"])
def test_samples_of_a_trained_network_are_as_good_as_real_points(kind):
    plan = Plan(shape=Shape("heart"), rows=2500, **QUICK)
    networks, losses = trained(plan)
    exam = Exam(plan)
    assert len(losses) == 1500 and [step for step, _ in networks] == moments(1500)
    first, last = networks[0][1], networks[-1][1]
    assert exam.losses(first)[0] == pytest.approx(1, abs=0.15)
    assert exam.lowest < exam.losses(last)[0] < exam.lowest + 0.02
    judge, left, most = Judge(plan.shape, 1000, 0), kept("linear", 50), SIZE + 0.1

    def ends(noise_in):
        walks = [Walk(kind, 50, 1000, seed) for seed in range(1, 4)]
        paths = [take_noise_away(noise_in, left, walk, most) for walk in walks]
        return np.mean([judge.distance(path[-1]) for path in paths]), judge.off(paths[0][-1])

    distance, off = ends(seen_by(plan, last))
    assert distance < judge.floor.max() and off < 3 * judge.floor_off, judge.floor
    # The formula that no network can beat leads to the same distance.
    data = plan.points()
    best, _ = ends(lambda x, t: best_noise(x, np.full(len(x), left[t]), data))
    assert distance == pytest.approx(best, abs=0.02)
    assert ends(seen_by(plan, first))[0] > 5 * judge.floor.max()


def test_a_few_points_are_learned_by_heart():
    plan = Plan(rows=12, **QUICK | {"steps": 3000})
    networks, _ = trained(plan)
    own, new = Exam(plan).losses(networks[-1][1])
    assert new > 1.5 * own
    end = take_noise_away(seen_by(plan, networks[-1][1]), kept("linear", 50), Walk(), SIZE)[-1]
    away = np.linalg.norm(end[:, None] - plan.points(), axis=2).min(axis=1)
    assert np.median(away) < 0.05


def test_the_same_plan_gives_the_same_numbers():
    short = {"steps": 40, "neurons": 16}
    one, again, other = (trained(Plan(**short, seed=s))[1] for s in (0, 0, 1))
    assert one == again and one != other


def test_the_arrows_are_the_answers_of_the_network():
    plan = Plan(neurons=16, steps=30)
    numbers = trained(plan)[0][-1][1]
    stands = levels(100, 10)
    noise = arrows(plan, numbers, stands)
    assert noise.shape == (10, 33 * 21, 2) and stands.tolist() == list(range(100, -1, -10))
    one = plan.net().noise(numbers, grid()[[50]].astype(np.float32), np.array([0.3]))
    assert noise[7][50] == pytest.approx(one[0], abs=1e-6)


def test_the_distance_of_a_moved_point():
    dot = Shape("drawing", drawing=(((0.5, 0.5),),), noise=0)
    judge = Judge(dot, 100, 0)
    assert judge.floor.max() == 0 and judge.floor_off == 0
    moved = np.full((100, 2), 0.5) + (0.3, 0)
    seen = np.mean([abs(np.cos(np.pi * k / SIDES)) for k in range(SIDES)])
    assert judge.distance(moved) == pytest.approx(0.3 * seen, rel=1e-6)
    assert judge.off(moved) == pytest.approx(0.3)


@pytest.mark.parametrize("name", [name for name in SHAPES if name != "drawing"])
def test_shapes_fill_the_field(name):
    points = Shape(name, text="AB", noise=0).points(5000, np.random.default_rng(0))
    most = np.abs(points).max(axis=0)
    assert most[0] <= WIDE + 1e-9 and most[1] <= SIZE + 1e-9
    assert most[0] > 0.99 * (WIDE if name == "text" else SIZE) or most[1] > 0.99 * SIZE


def test_points_are_spread_evenly_over_the_strokes():
    drawing = (((0.0, 0.0), (3.0, 0.0), (3.0, 1.0)), ((0.0, 2.0), (0.0, 1.0)))
    x, y = Shape("drawing", drawing=drawing, noise=0).points(50_000, np.random.default_rng(0)).T
    assert (y == 0).mean() == pytest.approx(3 / 5, abs=0.01)
    assert ((x == 3) & (y > 0)).mean() == pytest.approx(1 / 5, abs=0.01)
    assert x[y == 0].mean() == pytest.approx(1.5, abs=0.02)


def test_the_distance_to_the_strokes():
    drawing = (((0.0, 0.0), (2.0, 0.0)), ((1.0, 1.0),))
    shape = Shape("drawing", drawing=drawing)
    points = np.array([[1, 0.2], [3, 0], [-3, 4], [1, 0.9], [0.5, 0]])
    assert shape.away(points) == pytest.approx([0.2, 1, 5, 0.1, 0])
    # The thickness is a normal distribution to both sides of a line: its mean size is known.
    line = Shape("rings", noise=0.02)
    away = line.away(line.points(20_000, np.random.default_rng(0))).mean()
    assert away == pytest.approx(0.02 * np.sqrt(2 / np.pi), rel=0.03)


def test_every_letter_can_be_written():
    for letter in LETTERS:
        if letter != " ":
            assert Shape("text", text=letter).points(10, np.random.default_rng(0)).shape == (10, 2)


def finished(client, body):
    """Asks for one part after the other, as the page does."""
    answer, losses = client.post("/begin_diffusion", json=body).get_json(), []
    while True:
        losses += answer["loss"]
        if answer["state"] != "learning":
            return answer | {"loss": losses}
        asked = {"id": answer["id"], "since": len(losses)}
        answer = client.post("/train_diffusion", json=asked).get_json()
        assert answer["since"] == len(losses)


def test_over_http(client, post):
    body = {"shape": "text", "text": "hi", "steps": 60, "neurons": 16, "noise_steps": 20}
    result = finished(client, body)
    assert result["state"] == "done" and len(result["loss"]) == 60
    assert [m["step"] for m in result["moments"]] == moments(60)
    again = post("/begin_diffusion", **body | {"text": "HI ", "drawing": "not used"})
    assert again["id"] == result["id"] and again["state"] == "done"
    walk = post("/walk_diffusion", id=result["id"], moment=3, points=50, walk_steps=100)
    path = np.frombuffer(b64decode(walk["path"]), "<f4").reshape(21, 50, 2)
    assert walk["levels"] == list(range(20, -1, -1)) and len(walk["distance"]) == 21
    plan = Plan(shape=Shape("text", "HI"), steps=60, neurons=16, noise_steps=20)
    numbers = trained(plan)[0][3][1]
    most = np.abs(plan.points()).max()
    real = take_noise_away(
        seen_by(plan, numbers), kept("linear", 20), Walk("ddim", 100, 50, 1), most
    )
    assert path == pytest.approx(real, abs=1e-4)
    noise = post("/noise_diffusion", id=result["id"], points=50)
    path = np.frombuffer(b64decode(noise["path"]), "<f4").reshape(21, 50, 2)
    assert path[0] == pytest.approx(plan.points()[:50], abs=1e-6)
    field = post("/arrows_diffusion", id=result["id"], moment=0, walk_steps=10)
    assert len(b64decode(field["noise"])) == 10 * 33 * 21 * 2 * 4


def test_the_parts_of_a_training_do_not_change_it():
    plan = Plan(steps=60, neurons=12)
    whole, parted = Training(plan), Training(plan)
    whole.go_on(seconds=1000)
    parts = 0
    while parted.state == "learning":
        parted.go_on(seconds=0)
        parts += 1
    assert parts == 60 and whole.state == parted.state == "done"
    assert whole.describe() == parted.describe()
    assert whole.losses == trained(plan)[1]


def test_a_training_goes_on_where_it_stopped(client, post, monkeypatch):
    # Every request then learns one step.
    monkeypatch.setattr(Training.go_on, "__defaults__", (0,))
    body = {"steps": 20_000, "neurons": 8, "seed": 5}
    training = post("/begin_diffusion", **body)
    assert training["state"] == "learning" and training["step"] == 0
    for step in (1, 2, 3):
        part = post("/train_diffusion", id=training["id"], since=step - 1)
        assert part["step"] == step and len(part["loss"]) == 1
    # Nothing goes on by itself, and what is there already can be used.
    again = post("/begin_diffusion", **body)
    assert again["step"] == 3 and len(again["loss"]) == 3
    post("/walk_diffusion", id=training["id"], moment=0, points=20, walk_steps=3)


def test_a_card_is_given_the_same_training(client, post):
    """A graphics card learns from what Python learns from, and its end is taken as it is."""
    plan = {"steps": 25, "batch": 9, "neurons": 5, "seed": 3}
    id = post("begin_diffusion", **plan)["id"]
    begin, lessons = prepare(Plan(**plan))
    first = post("lessons_diffusion", id=id, since=0, count=10)
    then = post("lessons_diffusion", id=id, since=10, count=100)
    assert (unpacked(first["begin"]) == begin).all() and first["moments"] == moments(25)
    for key, part in zip(("x", "time", "noise"), zip(*lessons, strict=True), strict=True):
        there = np.concatenate([unpacked(first[key]), unpacked(then[key])])
        assert (there == np.concatenate(part).astype("f4").ravel()).all()
    _begun, *steps = train(Plan(**plan))
    networks = packed(np.concatenate([one for _step, _loss, one in steps if one is not None]))
    losses = np.array([loss for _step, loss, _network in steps])
    for wrong in (losses[1:], losses * np.nan):
        body = {"id": id, "losses": packed(wrong), "networks": networks}
        assert client.post("/take_diffusion", json=body).status_code == 400
    taken = post("take_diffusion", id=id, losses=packed(losses), networks=networks)
    other = Training(Plan(**plan))
    other.go_on(60)
    assert taken["state"] == "done" and taken["moments"] == other.describe()["moments"]
    assert taken["loss"] == pytest.approx(other.describe()["loss"], rel=1e-6)


def test_a_training_goes_from_one_program_to_another(post, client):
    plan = {"steps": 40, "neurons": 8, "seed": 21}
    id = post("begin_diffusion", **plan)["id"]
    assert client.post("/give_diffusion", json={"id": id}).status_code == 400  # it is not over
    while post("train_diffusion", id=id)["state"] == "learning":
        pass
    given, other = post("give_diffusion", id=id), create_app().test_client()
    other.post("/begin_diffusion", json=plan)
    assert other.post("/take_diffusion", json=given).get_json()["state"] == "done"
    walk = {"id": id, "moment": 5, "points": 30}
    assert other.post("/walk_diffusion", json=walk).get_json() == post("walk_diffusion", **walk)


def test_a_network_that_is_only_asked_says_the_same():
    net, rng = Plan(neurons=9).net(), np.random.default_rng(3)
    numbers, given = net.begin(rng), rng.normal(size=(7, net.sizes[0])).astype(np.float32)
    kept = given.copy()
    assert (net.ends(numbers, given) == net.run(numbers, given)[-1][0]).all()
    assert (given == kept).all()


def test_it_needs_no_threads_and_no_large_packages():
    """The version without a server cannot start threads, and has to load SciPy first."""
    code = """
import sys, threading
sys.modules["scipy"] = sys.modules["sklearn"] = None
def refuse(_thread): raise RuntimeError("can't start new thread")
threading.Thread.start = refuse
from app import create_app
client = create_app().test_client()
job = client.post("/begin_diffusion", json={"steps": 20, "neurons": 8}).get_json()
while job["state"] == "learning":
    job = client.post("/train_diffusion", json={"id": job["id"]}).get_json()
walk = client.post("/walk_diffusion", json={"id": job["id"], "moment": 3, "points": 20})
print(job["state"], walk.status_code)
"""
    folder = Path(__file__).resolve().parents[2]
    done = subprocess.run([sys.executable, "-c", code], cwd=folder, capture_output=True, text=True)
    assert done.stdout.split() == ["done", "200"], done.stderr


def test_a_huge_rate_says_so(client):
    body = {"rate": 1, "steps": 400, "neurons": 32, "layers": 6}
    result = finished(client, body)
    assert result["state"] in ("done", "diverged")
    walk = client.post("/walk_diffusion", json={"id": result["id"], "moment": 0})
    assert walk.status_code == 200


def test_numbers_that_become_too_large_end_the_training(monkeypatch):
    steps = iter([(0, None, Plan(neurons=2).net().begin(np.random.default_rng(0))), (1, 2.0, None)])
    monkeypatch.setattr("services.diffusion.diffusion_trainings.train", lambda _plan: steps)
    training = Training(Plan(neurons=2))
    training.go_on(1000)
    assert training.state == "diverged" and training.describe()["step"] == 1


@pytest.mark.parametrize(
    "wrong",
    [
        {"shape": "cow"},
        {"shape": "text"},
        {"shape": "text", "text": "ABCDEFGHI"},
        {"shape": "text", "text": "ş"},
        {"shape": "drawing"},
        {"shape": "drawing", "drawing": [[]]},
        {"shape": "drawing", "drawing": [[[0, 9]]]},
        {"shape": "drawing", "drawing": [[[0, "a"]]]},
        {"shape": "drawing", "drawing": [[[0, 0]] * 4000]},
        {"schedule": "none"},
        {"noise_steps": 201},
        {"layers": 0},
        {"neurons": 300},
        {"rate": 0},
        {"thickness": -1},
        {"steps": 20_000, "batch": 1024, "neurons": 256, "layers": 6},
    ],
)
def test_wrong_input_is_explained(client, wrong):
    answer = client.post("/begin_diffusion", json=wrong)
    assert answer.status_code == 400 and answer.get_json()["error"]


def test_unknown_trainings_and_moments(client):
    assert client.post("/train_diffusion", json={"id": "none"}).status_code == 404
    job = finished(client, {"steps": 10, "neurons": 8})
    for wrong in ({"moment": 99}, {"kind": "ode"}, {"walk_steps": 0}, {"points": 5000}):
        answer = client.post("/walk_diffusion", json={"id": job["id"]} | wrong)
        assert answer.status_code == 400 and answer.get_json()["error"]
