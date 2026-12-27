"""The two rivals: right slopes, the known losses, and measures that see what they should see."""

import subprocess
import sys
import threading
from base64 import b64decode
from pathlib import Path

import numpy as np
import pytest

from models import layers
from models.rivals import Discriminator, Generator
from services.data.shapes import SHAPES, Shape
from services.gan import gan_service
from services.gan.gan_service import RULES, Cover, Plan, Witness, moments, play, pushes
from services.gan.gan_trainings import Game

QUICK = {"g_neurons": 8, "d_neurons": 8, "g_layers": 2, "d_layers": 2, "steps": 30, "batch": 16}


def measured(function, numbers, by=1e-5):
    """The slope of a function in every number, from its values on both sides."""
    ways = by * np.eye(numbers.size)
    values = [
        (
            function(numbers + w.reshape(numbers.shape))
            - function(numbers - w.reshape(numbers.shape))
        )
        for w in ways
    ]
    return np.array(values).reshape(numbers.shape) / (2 * by)


@pytest.fixture(params=[0, 2], ids=["no waves", "waves"])
def judge(request):
    """A discriminator with numbers of 8 bytes, and some points."""
    rng = np.random.default_rng(3)
    net = Discriminator((5, 4, 3), request.param)
    numbers = net.begin(rng).astype(float) + 0.3 * rng.normal(size=net.count)
    return net, numbers, rng.normal(size=(12, 2))


@pytest.mark.parametrize("in_browser", [False, True])
def test_the_slope_of_the_penalty_is_the_measured_one(judge, in_browser, monkeypatch):
    monkeypatch.setattr(layers, "IN_BROWSER", in_browser)
    net, numbers, x = judge
    value, slope = net.penalty(numbers, x)
    steep = np.hypot(*measured(lambda points: net.answers(numbers, points).sum(), x).T)
    assert value == pytest.approx(((steep - 1) ** 2).mean(), rel=1e-7)
    assert slope == pytest.approx(measured(lambda w: net.penalty(w, x)[0], numbers), abs=1e-7)
    assert np.abs(slope).max() > 0.01


@pytest.mark.parametrize("loss", RULES)
def test_the_slopes_of_both_losses_are_the_measured_ones(judge, loss):
    net, numbers, made = judge
    lose, lose_against = RULES[loss]
    real = made[::-1] + 0.5

    def lost(w):
        parts = lose(net.answers(w, real), net.answers(w, made))
        return sum(part.sum() for part, _slope in parts)

    out = net.run(numbers, net.look(np.concatenate([real, made])))
    answers = out[-1][0][:, 0]
    pull = np.concatenate([s for _part, s in lose(answers[:12], answers[12:])])[:, None]
    assert net.back(numbers, out, pull) == pytest.approx(measured(lost, numbers), abs=1e-7)

    # The pushes on the made points are the way downhill for the generator.
    out = net.run(numbers, net.look(made))
    slope = net.way_back(numbers, made, out, lose_against(out[-1][0][:, 0])[1][:, None])
    down = measured(lambda x: lose_against(net.answers(numbers, x))[0].sum(), made)
    assert slope == pytest.approx(down, abs=1e-8)
    plan = Plan(loss=loss, d_layers=3, d_neurons=4, d_waves=2)
    w = plan.discriminator.begin(np.random.default_rng(0))
    given = made.astype(np.float32)
    down = measured(
        lambda x: lose_against(plan.discriminator.answers(w.astype(float), x))[0].sum(), made
    )
    assert pushes(plan, w, given)[1] == pytest.approx(-down, abs=1e-5)


@pytest.mark.parametrize("loss", RULES)
def test_the_generator_learns_through_the_discriminator(judge, loss):
    net, numbers, _x = judge
    maker, rng = Generator(3, (4, 3)), np.random.default_rng(1)
    own, z = maker.begin(rng).astype(float), rng.uniform(-1, 1, (12, 3))
    lose = RULES[loss][1]

    def lost(w):
        return lose(net.answers(numbers, maker.run(w, z)[-1][0]))[0].mean()

    out = maker.run(own, z)
    seen = net.run(numbers, net.look(out[-1][0]))
    pull = net.way_back(numbers, out[-1][0], seen, lose(seen[-1][0][:, 0])[1][:, None] / 12)
    assert maker.back(own, out, pull) == pytest.approx(measured(lost, own), abs=1e-8)


def test_the_losses_by_hand():
    real, made = np.array([0.0, 2.0]), np.array([-1.0, 1000.0])
    d, g = RULES["classic"]
    (of_real, _), (of_made, _) = d(real, made)
    assert of_real == pytest.approx([np.log(2), np.log(1 + np.exp(-2))])
    assert of_made == pytest.approx([np.log(1 + np.exp(-1)), 1000])
    assert g(made)[0] == pytest.approx([np.log(1 + np.e), 0])
    # The first loss is log(1 - chance): where the points are found out it is flat, so that they are
    # not pushed. The classic one pushes hardest there.
    far = np.array([-30.0])
    assert abs(RULES["saturating"][1](far)[1][0]) < 1e-12
    assert g(far)[1][0] == pytest.approx(-1)
    (of_real, _), (of_made, _) = RULES["wgan"][0](real, made)
    assert (of_real + of_made).tolist() == [-1, 998]


@pytest.mark.parametrize("name", [name for name in SHAPES if name != "drawing"])
def test_real_points_cover_every_part_of_a_shape(name):
    shape = Shape(name, text="GAN" if name == "text" else "", noise=0.02)
    cover, points = Cover(shape), shape.points(1000, np.random.default_rng(2))
    counts = cover.count(points)
    assert cover.covered(counts, 1000) == cover.parts == len(counts)
    assert counts.sum() > 990


def test_the_ring_counts_its_dots():
    ring = Shape("ring", noise=0.05)
    cover, points = Cover(ring), ring.points(800, np.random.default_rng(0))
    assert cover.parts == 8
    angle = np.round(np.arctan2(points[:, 1], points[:, 0]) / (np.pi / 4)).astype(int) % 8
    assert sorted(cover.count(points)) == sorted(np.bincount(angle, minlength=8))
    # Only three dots, and a cloud in the middle that is close to none.
    three = np.concatenate([points[angle < 3], np.zeros((300, 2))])
    counts = cover.count(three)
    assert cover.covered(counts, len(three)) == 3
    assert counts.sum() == (angle < 3).sum()


def test_the_nearest_place_against_plain_loops():
    shape, rng = Shape("heart", noise=0), np.random.default_rng(5)
    points = rng.normal(size=(250, 2)) * 1.5
    line = shape.points(200_000, rng)
    away, place = shape.nearest(points)
    plain = np.array([np.hypot(*(line - p).T).min() for p in points])
    assert away == pytest.approx(plain, abs=2e-3)
    assert 0 <= place.min() and place.max() <= 1


def test_what_the_witness_sees():
    plan = Plan(**QUICK, noise=4)
    g, d = [(g.copy(), d.copy()) for _losses, g, d in play(plan)][-1]
    seen, witness = Witness(plan).look(g, d), Witness(plan)
    net = plan.discriminator
    at = gan_service.ground()
    chance = 1 / (1 + np.exp(-net.answers(d, at)))
    assert seen["ground"] == pytest.approx(2 * chance - 1, abs=1e-6)
    assert at[0].tolist() == pytest.approx([-5.2, -3.6]) and at[1][0] > at[0][0]
    corner = np.array([[-1, -1, 0, 0]], np.float32)
    assert seen["sheet"][0] == pytest.approx(plan.generator.run(g, corner)[-1][0][0], abs=1e-6)
    assert seen["made"].mean(axis=0) == pytest.approx(seen["middle"])
    assert seen["distance"] == witness.judge.distance(seen["made"])


def test_a_score_is_seen_from_the_middle_of_both_clouds():
    plan = Plan(**QUICK, loss="wgan")
    _losses, g, d = next(play(plan))
    before = Witness(plan).look(g, d)
    # The same discriminator with all scores 7 higher is the same opponent.
    d[-1] += 7
    after = Witness(plan).look(g, d)
    assert after["ground"] == pytest.approx(before["ground"], abs=1e-5)
    assert after["answer_made"] == pytest.approx(before["answer_made"] + 7, abs=1e-5)


def test_both_learn():
    plan = Plan(steps=1000)
    ends = [(g.copy(), d.copy()) for losses, g, d in play(plan) if losses is None]
    *_, (_losses, g, d) = play(plan)
    witness = Witness(plan)
    first, last = witness.look(*ends[0]), witness.look(g, d)
    assert last["distance"] < first["distance"] / 4
    assert first["covered"] <= 3 and last["covered"] >= 15
    assert 0.35 < last["answer_made"] < 0.65


def test_the_parts_of_a_game_do_not_change_it():
    plan = Plan(**QUICK, loss="wgan", d_steps=2)
    whole, parts = Game(plan), Game(plan)
    whole.go_on(1000)
    asked = 0
    while parts.state == "learning":
        parts.go_on(0)
        asked += 1
    assert asked == 30 and whole.state == "done"
    assert whole.losses == parts.losses
    for one, other in zip(whole.frames, parts.frames, strict=True):
        assert all(np.array_equal(one[key], other[key]) for key in one)
    assert [frame["step"] for frame in whole.frames] == sorted(moments(30)) == list(range(31))


def test_numbers_that_become_too_large_end_the_game():
    game = Game(Plan(**QUICK | {"steps": 500}, loss="wgan", g_rate=3.0, d_rate=3.0))
    game.go_on(1000)
    assert game.state == "diverged"
    assert np.isfinite(game.losses).all()


def test_over_http(client):
    choices = client.get("/gan_choices").get_json()
    assert [loss["name"] for loss in choices["loss"]] == list(RULES)
    assert "ring" in [shape["name"] for shape in choices["shape"]]
    begun = client.post("/begin_gan", json=QUICK | {"shape": "ring"}).get_json()
    assert (begun["state"], begun["step"], begun["parts"], begun["dots"]) == (
        "learning",
        0,
        8,
        True,
    )
    assert begun["moments"] == 31
    assert len(b64decode(begun["real"])) == 1000 * 2 * 4
    frames, losses, job = begun["frames"], [], begun
    while job["state"] == "learning" or job["more"]:
        asked = {"id": begun["id"], "since": len(losses), "frames": len(frames)}
        job = client.post("/train_gan", json=asked).get_json()
        losses += job["losses"]
        frames += job["frames"]
    assert (job["state"], len(losses), len(frames)) == ("done", 30, 31)
    columns, rows = begun["grid"]
    assert len(b64decode(frames[-1]["ground"])) == columns * rows * 4
    assert len(b64decode(frames[-1]["push"])) == 300 * 2 * 4
    # The same settings find the finished game.
    again = client.post("/begin_gan", json=QUICK | {"shape": "ring"}).get_json()
    assert (again["id"], again["state"], again["losses"]) == (begun["id"], "done", losses)


def test_the_penalty_only_counts_where_it_is_used(client):
    def name(**plan):
        return client.post("/begin_gan", json=QUICK | plan).get_json()["id"]

    assert name(penalty=3) == name(penalty=5)
    assert name(penalty=3, loss="wgan") != name(penalty=5, loss="wgan")


@pytest.mark.parametrize(
    "wrong",
    [
        {"loss": "other"},
        {"shape": "square of nothing"},
        {"noise": 1},
        {"g_layers": 0},
        {"d_neurons": 129},
        {"d_steps": 11},
        {"d_waves": -1},
        {"g_rate": 0},
        {"momentum": 1},
        {"penalty": -1, "loss": "wgan"},
        {"batch": 7},
        {"steps": 10_001},
        {"seed": "none"},
        {"shape": "drawing"},
        {"g_layers": 5, "g_neurons": 128, "batch": 1024, "steps": 10_000},
    ],
)
def test_wrong_input_is_explained(client, wrong):
    answer = client.post("/begin_gan", json=wrong)
    assert answer.status_code == 400
    assert answer.get_json()["error"]


def test_unknown_games(client):
    assert client.post("/train_gan", json={"id": "nothing"}).status_code == 404


def test_it_needs_no_large_packages():
    code = (
        "import sys, services.gan.gan_trainings\n"
        "assert not [m for m in sys.modules if m.startswith(('scipy', 'sklearn'))]"
    )
    folder = Path(__file__).resolve().parents[2]
    subprocess.run([sys.executable, "-c", code], cwd=folder, check=True)


def test_a_game_may_go_on_in_another_thread_and_be_given_up():
    """A server answers every request in a thread of its own."""
    before = np.geterr()
    game = Game(Plan(**QUICK))
    threads = [threading.Thread(target=game.go_on, args=(0,)) for _ in range(3)]
    for thread in threads:
        thread.start()
        thread.join()
    assert len(game.losses) == 3
    game._steps.close()
    assert np.geterr() == before
