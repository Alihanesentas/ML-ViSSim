"""The equations that the pages with a calculation of their own show in the lab.

As in test_told.py: the numbers in a formula give its result, which is the one of the calculation.
"""

import numpy as np
import pytest
from test_told import check

from api import physics_routes
from core.told import packed
from services.attention.attention_equations import told as told_attention
from services.attention.attention_service import Course
from services.attention.attention_service import Plan as Reading
from services.borders import border_service
from services.borders.border_steps import METHODS, Learner
from services.clusters import cluster_service
from services.data.cluster_data import Recipe, make_cloud
from services.diffusion import diffusion_service
from services.gan import gan_service, gan_trainings
from services.physics import comparing


@pytest.fixture(autouse=True)
def exact(monkeypatch):
    """The numbers as they were calculated, before they are shortened for the page."""
    for where in (border_service, cluster_service, gan_trainings, physics_routes):
        monkeypatch.setattr(where, "short_math", lambda math: math)


def every(steps):
    """Every step but the first shows a formula, and all are right."""
    counts = [check(step) for step in steps]
    assert len(counts) > 1 and all(counts[1:]), counts
    assert max(len(str(packed(step))) for step in steps) < 30_000


@pytest.mark.parametrize("kind", ["moons", "spirals"])
@pytest.mark.parametrize(
    "learner",
    [Learner(name, trees=12) for name in METHODS]
    + [Learner("street", kernel=kernel) for kernel in ("power", "round")],
    ids=lambda one: f"{one.method} {one.kernel}",
)
def test_the_numbers_of_a_classifier(learner, kind):
    classes = border_service.make_classes(border_service.Mix(kind=kind, rows=60, seed=1))
    every([step.get("math", []) for step in border_service.learn(classes, learner)["frames"]])


@pytest.mark.parametrize("groups", [1, 4, 8])
@pytest.mark.parametrize(
    ("method", "shape"),
    [(name, "full") for name in cluster_service.METHODS]
    + [("mixture", "diagonal"), ("mixture", "round")],
)
def test_the_numbers_of_a_grouping(method, shape, groups):
    recipe = Recipe(
        kind="blobs", rows=200, noise=0.08, groups=4, spread=0.2, uneven=0, unlike=0, stretch=1,
        strays=0.05, seed=0, added=(),
    )  # fmt: skip
    search = cluster_service.Search(method=method, shape=shape, groups=groups)
    found = cluster_service.ClusterService().find(make_cloud(recipe), search)
    every(found["math"] if method == "density" else [step["math"] for step in found["frames"]])


TEXT = "the cat sat on the mat and the dog sat on the log. " * 20


@pytest.mark.parametrize(
    "plan",
    [
        Reading(steps=12),
        Reading(task="text", text=TEXT, length=16, layers=2, heads=4, network=True, steps=6),
        Reading(task="brackets", symbols=2, layers=2, steps=6, positions=False),
    ],
    ids=lambda plan: plan.task,
)
def test_the_numbers_of_a_transformer(plan):
    course = Course(plan)
    tokens, on = course.lessons.kept_back.tokens[0].tolist(), np.ones((plan.layers, plan.heads))
    for _step, network in course.train():
        for count in (1, 3, course.task.places):
            assert check(told_attention(course, network, tokens[:count], on))


def test_the_numbers_of_a_diffusion():
    plan = diffusion_service.Plan(steps=30, noise_steps=40, rows=300)
    network = [one for *_, one in diffusion_service.train(plan) if one is not None][-1]
    math = []
    diffusion_service.add_noise(plan, 50, math)
    every(math)
    kept = diffusion_service.kept(plan.schedule, plan.noise_steps)
    for kind in ("ddim", "ddpm"):
        math, walk = [], diffusion_service.Walk(kind, 20, 30, 1)
        seen = diffusion_service.seen_by(plan, network)
        diffusion_service.take_noise_away(seen, kept, walk, 2.0, math)
        every(math)


@pytest.mark.parametrize("loss", gan_service.LOSSES)
def test_the_numbers_of_two_rivals(loss):
    game = gan_trainings.Game(gan_service.Plan(loss=loss, steps=12, batch=16))
    while game.state == "learning":
        game.go_on()
    every([frame["math"] for frame in game.frames])


SPRING = {
    "text": "u_tt + 0.4*u_t + 4*u = 0\nu(0) = 1\nu_t(0) = 0",
    "columns": [{"name": "t", "low": 0, "high": 10}],
    "network": {"steps": 60},
    "data": {"count": 20, "noise": 0.05},
}
HEAT = {
    "text": "u_t = 0.1*u_xx\nu(x, 0) = sin(pi*x)\nu(0, t) = 0\nu(1, t) = 0",
    "columns": [{"name": "x", "low": 0, "high": 1}, {"name": "t", "low": 0, "high": 1}],
    "network": {"steps": 30},
    "data": {"count": 20, "noise": 0.02},
}


@pytest.mark.parametrize("body", [SPRING, HEAT], ids=["spring", "heat"])
def test_the_numbers_of_the_losses_with_physics(body):
    asked = physics_routes.Asked(body)
    plan, truth = asked.plan(), asked.truth()
    seen = asked.measured(plan, truth, 0)
    found = comparing.compare(plan, truth, seen, asked.shown())
    for k in range(len(found["methods"])):
        every([step[k] for step in found["math"]])


def test_the_numbers_of_a_place_in_a_text(post):
    """The page asks for them when somebody points at a place."""
    job = post("/train_attention", task="copy", steps=12)["id"]
    while post("/continue_attention", id=job)["state"] == "running":
        pass
    math = post("/told_attention", id=job, moment=0, tokens=[1, 2, 1], off=[])["math"]
    assert math and all(one["lead"] and one["rows"] for one in math)
