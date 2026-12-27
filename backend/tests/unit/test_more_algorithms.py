"""The algorithms beyond the first nine: right numbers, and what each of them is known for."""

from base64 import b64decode

import numpy as np
import pytest

from algorithms import ALGORITHMS
from algorithms.along_a_line import _lowest_inside
from algorithms.schedules import CONSTANT, PLANS, share
from services import DataService
from services.surfaces.model_service import ModelService
from services.surfaces.simulation_service import SimulationService
from services.surfaces.starts_service import try_starts

DATA = DataService().generate("curve", seed=1)
MODELS = ModelService()
CURVE = MODELS.get("curve_regression")
HIMMELBLAU = MODELS.get("himmelblau")


def run(name, model=CURVE, start=None, steps=300, data=DATA, **settings):
    start = np.array(model.view(data).start if start is None else start, dtype=float)
    return SimulationService().run(model, ALGORITHMS.get(name)(settings), data, start, steps)


def company(found):
    places = np.frombuffer(b64decode(found["company"]["places"]), "<f4")
    return places.reshape(found["steps"] + 1, found["company"]["count"], 2)


# Where PyTorch 2.16 is after 40 steps on Himmelblau's surface from (-1, 2), in double precision.
PYTORCH = {
    "AdaGrad": ({"learning_rate": 0.1}, [-2.1723053227473574, 2.913569397809963]),
    "RMSProp": ({}, [-2.7979665486890712, 3.131068181500881]),
    "Adadelta": ({}, [-2.7217569442193206, 3.062917012455063]),
    "RProp": ({}, [-2.8054012557885444, 3.1313246960025602]),
    "Adam": ({"learning_rate": 0.05}, [-2.8658563067020055, 3.237592490835307]),
    "AdamW": ({"learning_rate": 0.05}, [-2.841027434598849, 3.226737177286225]),
    "Nadam": ({"learning_rate": 0.05}, [-2.7011108102300962, 3.148452539616573]),
    "AMSGrad": ({"learning_rate": 0.05}, [-2.8657535779422147, 3.237554002627107]),
    "Adamax": ({"learning_rate": 0.05}, [-2.7482860236559237, 3.1883037555897134]),
    "RAdam": ({"learning_rate": 0.0005}, [-1.0625287445406055, 2.120418137381921]),
    "Momentum": ({"learning_rate": 0.0005}, [-2.683794485779202, 3.0711089774006304]),
}


@pytest.mark.parametrize("name", PYTORCH)
def test_the_same_path_as_pytorch(name):
    settings, there = PYTORCH[name]
    found = run(name, HIMMELBLAU, [-1, 2], 40, **settings)
    # Adamax and RAdam add their tiny number at another place, which shows in the tenth digit.
    assert [found["w0"][-1], found["w1"][-1]] == pytest.approx(there, rel=1e-9)


@pytest.mark.parametrize(
    "name",
    ["SteepestDescent", "CoordinateDescent", "ConjugateGradient", "BFGS", "LBFGS", "TrustRegion",
     "NelderMead", "ParticleSwarm", "DifferentialEvolution", "CMAES", "RProp", "Nadam", "AMSGrad",
     "AdaBelief"],
)  # fmt: skip
def test_they_find_the_lowest_point(name):
    found = run(name)
    assert found["stopped"] == "minimum"
    assert [found["w0"][-1], found["w1"][-1]] == pytest.approx(CURVE.minimum(DATA), abs=1e-4)


@pytest.mark.parametrize("name", [a.name for a in ALGORITHMS])
@pytest.mark.parametrize("model", ["curve_regression", "rosenbrock", "styblinski_tang"])
def test_every_algorithm_gets_lower_from_anywhere(name, model):
    model, kind = MODELS.get(model), ALGORITHMS.get(name)
    if not kind.works_with(model) or name in ("OwnRule", "BruteForce"):
        return
    small = {"learning_rate": 0.001} if kind.follows_slope or name == "RAdam" else {}
    found = run(name, model, **small)
    assert found["stopped"] != "diverged"
    assert min(found["cost"]) < found["cost"][0]


def test_conjugate_directions_need_two_steps_on_a_bowl():
    for kind in ("polak", "fletcher"):
        assert run("ConjugateGradient", kind=kind)["steps"] == 2


def test_steepest_descent_turns_by_right_angles():
    found = run("SteepestDescent")
    ways = np.diff([found["w0"], found["w1"]], axis=1).T[:6]
    ways /= np.linalg.norm(ways, axis=1)[:, None]
    assert np.abs((ways[1:] * ways[:-1]).sum(axis=1)).max() < 2e-3


def test_coordinate_descent_moves_one_number_at_a_time():
    ways = np.diff([run("CoordinateDescent")[w] for w in ("w0", "w1")], axis=1)
    assert (ways.prod(axis=0) == 0).all()


def test_lion_moves_both_numbers_by_the_learning_rate():
    ways = np.diff([run("Lion", steps=50)[w] for w in ("w0", "w1")], axis=1)
    assert np.abs(ways) == pytest.approx(0.03)


def test_the_pull_of_adamw_and_the_penalty_of_ftrl():
    lowest = np.abs(CURVE.minimum(DATA))
    pulled = run("AdamW", steps=3000, weight_decay=0.5)
    assert np.abs([pulled["w0"][-1], pulled["w1"][-1]]).sum() < lowest.sum() - 0.01
    # A penalty larger than any slope at 0 leaves nothing but 0 itself.
    strict = run("FTRL", start=[0.3, -0.2], steps=2000, l1=1000)
    assert [strict["w0"][-1], strict["w1"][-1]] == [0, 0]


def test_the_mean_of_a_trembling_walk_lies_lower():
    settings = {"learning_rate": 0.02, "batch_size": 4, "seed": 3}
    plain = run("StochasticGradientDescent", steps=2000, **settings)
    mean = run("AveragedSGD", steps=2000, begin=200, **settings)
    assert np.mean(mean["excess_cost"][-200:]) < np.mean(plain["excess_cost"][-200:]) / 5
    # The small ball is the walk of plain stochastic gradient descent.
    walker = company(mean)[1:, 0]
    assert walker == pytest.approx(np.array([plain["w0"][1:], plain["w1"][1:]]).T, abs=1e-6)


def test_a_falling_rate_brings_stochastic_descent_to_rest():
    settings = {"learning_rate": 0.1, "batch_size": 4, "seed": 3}
    plain = run("StochasticGradientDescent", steps=1000, **settings)
    falling = run("StochasticGradientDescent", steps=1000, schedule="cosine", span=1000, **settings)
    assert np.mean(falling["excess_cost"][-50:]) < np.mean(plain["excess_cost"][-50:]) / 10
    assert plain["rate"] is None and falling["rate"][0] == 0.1
    assert falling["rate"][-1] == pytest.approx(0.001, rel=0.01)


@pytest.mark.parametrize("name", PLANS)
def test_every_plan_stays_between_nothing_and_the_whole_rate(name):
    parts = [share(name, step, 200) for step in range(401)]
    assert 0 < min(parts) and max(parts) <= 1
    assert max(parts) > 0.99
    if name in ("steps", "linear", "exponential", "inverse", "cosine"):
        assert parts[0] == 1 and (np.diff(parts) <= 0).all()
    assert (name == CONSTANT) == (min(parts) == 1)


def test_the_span_matters_only_with_a_plan():
    span = next(h for h in ALGORITHMS.get("Adam").hyperparameters if h.name == "span")
    assert span.as_dict()["unless"] == ("schedule", CONSTANT)
    assert run("Adam", span=7)["cost"] == run("Adam")["cost"]
    assert run("Adam", schedule="steps")["cost"] != run("Adam")["cost"]


def test_the_triangle_follows_its_three_corners():
    found = run("NelderMead", HIMMELBLAU)
    corners = company(found)
    assert np.isnan(corners[0]).all() and found["company"]["shape"] == "ring"
    places = np.array([found["w0"], found["w1"]]).T[1:]
    # The ball stands on one of the corners, and that is the lowest.
    away = np.abs(corners[1:] - places[:, None]).max(axis=2)
    assert away.min(axis=1).max() < 1e-6
    assert (np.diff(found["cost"]) <= 0).all()


def test_the_cloud_of_cma_shrinks_at_the_bottom():
    found = run("CMAES", HIMMELBLAU)
    wide = company(found)[1:].std(axis=1).max(axis=1)
    assert wide[-1] < 1e-5 < 0.1 < wide[0]


def test_a_trust_region_never_leaves_its_circle_and_never_climbs():
    found = run("TrustRegion", MODELS.get("rosenbrock"))
    assert (np.diff(found["cost"]) <= 0).all()
    circles = company(found)[1:].astype(float)
    middle, places = circles.mean(axis=1), np.array([found["w0"], found["w1"]]).T
    radius = np.linalg.norm(circles[:, 0] - middle, axis=1)
    assert middle == pytest.approx(places[:-1], abs=1e-6)
    assert (np.linalg.norm(np.diff(places, axis=0), axis=1) <= radius + 1e-6).all()


def test_the_lowest_place_inside_a_circle():
    """Compared with 100,000 places on the edge and inside."""
    rng = np.random.default_rng(1)
    angle, far = rng.uniform(0, 2 * np.pi, 100_000), np.sqrt(rng.uniform(0, 1, 100_000))
    far[:50_000] = 1
    for _ in range(20):
        slope, bend, radius = rng.normal(size=2), rng.normal(size=(2, 2)), rng.uniform(0.1, 3)
        bend = bend + bend.T
        places = radius * far[:, None] * np.stack([np.cos(angle), np.sin(angle)], axis=1)
        heights = places @ slope + ((places @ bend) * places).sum(axis=1) / 2
        step = _lowest_inside(slope, bend, radius)
        assert np.linalg.norm(step) <= radius * (1 + 1e-9)
        assert slope @ step + step @ bend @ step / 2 <= heights.min() + 1e-6
    # On the top of a ridge the slope says nothing, and the step goes down all the same.
    step = _lowest_inside(np.zeros(2), np.diag([-2.0, 1.0]), 1.5)
    assert np.abs(step) == pytest.approx([1.5, 0], abs=1e-6)


def test_a_search_by_guesses_tries_each_place_once_and_ends():
    found = run("BayesianSearch", HIMMELBLAU, tries=30)
    assert found["stopped"] == "finished" and found["steps"] == 30
    places = company(found)[-1]
    assert len(np.unique(places.round(9), axis=0)) == 31
    assert found["excess_cost"][found["best_step"]] < 2


@pytest.mark.parametrize("model", ["styblinski_tang", "himmelblau", "curve_regression"])
def test_annealing_climbs_while_it_is_hot(model):
    early, late = [], []
    for seed in range(5):
        rises = np.diff(run("SimulatedAnnealing", MODELS.get(model), seed=seed)["cost"])
        early.append(np.maximum(rises[:60], 0))
        late.append(np.maximum(rises[-60:], 0))
    early, late = np.concatenate(early), np.concatenate(late)
    # Cold, it climbs more rarely, and never far.
    assert (early > 0).sum() > 2 * (late > 0).sum()
    assert early.sum() > 20 * late.sum()


def test_flocks_find_the_deepest_valley_more_often_than_a_ball():
    model = MODELS.get("styblinski_tang")
    share_of = {
        name: try_starts(model, ALGORITHMS.get(name)(given), DATA, 200, 6)["arrived"]
        for name, given in {
            "GradientDescent": {"learning_rate": 0.02},
            "ParticleSwarm": {"reach": 4},
            "DifferentialEvolution": {"reach": 4},
        }.items()
    }
    assert share_of["GradientDescent"] < 0.35
    assert share_of["ParticleSwarm"] > 0.6 and share_of["DifferentialEvolution"] > 0.6


def test_chance_repeats_exactly_and_depends_on_the_seed():
    for name in ("SimulatedAnnealing", "ParticleSwarm", "DifferentialEvolution", "CMAES",
                 "GeneticAlgorithm", "BayesianSearch"):  # fmt: skip
        one, again, other = (run(name, HIMMELBLAU, steps=20, seed=s)["cost"] for s in (1, 1, 2))
        assert one == again != other


def test_every_look_of_a_flock_is_counted():
    found = try_starts(HIMMELBLAU, ALGORITHMS.get("CMAES")({"throws": 10}), DATA, 100, 4)
    assert found["median_looks"] == 10 * found["median_steps"]


def test_the_catalog_sorts_them_into_families(client):
    families = [a["family"] for a in client.get("/catalog").get_json()["algorithms"]]
    # Every family stands together, so that a list can be parted.
    assert len(dict.fromkeys(families)) == 5
    assert sum(a != b for a, b in zip(families, families[1:], strict=False)) == 4
