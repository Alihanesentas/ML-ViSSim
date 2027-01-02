"""Numbers of the app next to numbers from elsewhere: published values, other programs, algebra.

Each check calculates something with the code of the app and again without it, and gives the largest
difference. `validation_page.py` writes `docs/validation.md` from them, and `test_validation.py`
compares that page with a new measurement.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from mealpy_cases import HEIGHTS, HERD, SHARE, averages
from mealpy_numbers import MEALPY_NUMBERS
from pytorch_cases import CASES, numbers
from pytorch_numbers import PYTORCH_NUMBERS

from algorithms import ALGORITHMS
from algorithms.along_a_line import _lowest_inside
from algorithms.populations import _below, _guess
from core.expressions import FUNCTIONS
from core.graph import Program
from core.script import Script
from labs import (
    LABS,
    dimensions,
    forecast,
    front,
    memory,
    offspring,
    tables,
    tracking,
    zoo,
)
from labs.grounds import EDGE, GROUNDS, Ground
from labs.lab import Dial
from labs.making import Coder
from models import MODELS
from models.activations import ACTIVATIONS
from services.data.dataset import Dataset
from services.data.distance_service import SIDES, Judge
from services.data.shapes import Shape
from services.networks.optimizers import Steps
from services.networks.training_service import Net, Plan

EPS = np.finfo(float).eps

ROUNDING = "rounding"  # only the last digits differ, and they depend on the processor
METHOD = "method"  # an approximation that the app makes on purpose
CHANCE = "chance"  # fixed seeds; the error is counted in standard errors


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


@dataclass(frozen=True)
class Check:
    method: str
    reference: str
    quantity: str
    tolerance: float
    why: str
    kind: str
    measure: Callable[[], float]
    covers: tuple[str, ...]
    # The reference in a few words, for the line on the page of the app. The same method may be
    # compared with several things: the line names the last one that has such a name.
    short: str = ""
    how: str = ""  # how well they agree, if digits do not say it
    part: str = ""  # what was compared, if it is not the whole method
    rest: str = ""  # a sentence on what was not


CHECKS: list[Check] = []


def check(method, reference, quantity, tolerance, why, kind=ROUNDING, covers=(), **line):
    def keep(measure):
        CHECKS.append(
            Check(method, reference, quantity, tolerance, why, kind, measure, covers, **line)
        )
        return measure

    return keep


def off(found, wanted, least=0.0) -> float:
    """The largest difference, as a part of the largest wanted number."""
    found, wanted = np.asarray(found, dtype=float), np.asarray(wanted, dtype=float)
    assert found.shape == wanted.shape, (found.shape, wanted.shape)
    size = max(float(np.abs(wanted).max()), least)
    return float(np.abs(found - wanted).max()) / size


# ---- Models


def norris():
    """36 calibrations of an ozone monitor (NIST StRD). SciPy brings the file for its own tests."""
    import scipy.stats

    path = Path(scipy.stats.__file__).parent / "tests/data/nist_linregress/Norris.dat"
    if not path.exists():
        return None
    rows = path.read_text().splitlines()[60:96]
    return np.array([row.split() for row in rows], dtype=float).T


@check(
    "Linear regression",
    "NIST StRD, data set Norris: certified to 15 digits",
    "lowest point, and the sum of squares there",
    1e-11,
    "error of least squares: ε (κ + κ² · residual / size) with κ ≈ 850, times 36 rows",
    covers=("model linear_regression",),
)
def _norris():
    if (data := norris()) is None:
        return math.nan
    y, x = data
    rows, model = Dataset("norris", "Norris", x, y), MODELS.get("linear_regression")
    w = np.array(model.find_minimum(rows))
    certified = [-0.262323073774029, 1.00211681802045]
    squares = 2 * len(x) * model.calculate_cost(rows, w)
    return max(off(w, certified), off([squares], [26.6173985294224]))


@check(
    "Logistic regression with a weight for class 1",
    "LogisticRegression of scikit-learn (newton-cholesky)",
    "lowest point, 6 settings",
    1e-9,
    "scikit-learn stops at a slope of 1e-12, divided by the least curvature, 1e-3",
    covers=("model logistic_regression",),
)
def _logistic():
    from sklearn.linear_model import LogisticRegression

    # scikit-learn 1.10 has alpha instead of C.
    new = "alpha" in LogisticRegression().get_params()
    rng, worst = np.random.default_rng(3), 0.0
    x = rng.normal(size=120)
    y = (rng.random(120) < 1 / (1 + np.exp(-0.4 - 1.5 * x))).astype(float)
    for weight, penalty in product((0.3, 1, 6), (0.001, 0.1)):
        model = MODELS.get("logistic_regression").variant(weight=weight, penalty=penalty)
        price = {"alpha": len(x) * penalty} if new else {"C": 1 / (len(x) * penalty)}
        there = LogisticRegression(
            **price, fit_intercept=False, class_weight={0: 1.0, 1: weight},
            solver="newton-cholesky", tol=1e-12, max_iter=200,
        ).fit(np.column_stack([np.ones(len(x)), x]), y)  # fmt: skip
        found = model.find_minimum(Dataset("two", "Two classes", x, y))
        worst = max(worst, off(found, there.coef_[0]))
    return worst


@check(
    "Himmelblau, Styblinski–Tang, Rosenbrock",
    "roots of the polynomials that belong to them, from NumPy; (1, 1) for Rosenbrock",
    "every lowest place",
    1e-13,
    "roots of polynomials of degree 4 and 3, all of them single",
    covers=("model himmelblau", "model styblinski_tang", "model rosenbrock"),
)
def _landscapes():
    # (x² + y − 11)² + (x + y² − 7)² is 0 where y = 11 − x² and x + (11 − x²)² = 7.
    roots = np.roots([1, 0, -22, 1, 114])
    himmelblau = sorted((float(x), 11 - float(x) ** 2) for x in roots.real)
    low = min(np.roots([4, 0, -32, 5]).real)
    rows, worst = None, 0.0
    wanted = {"himmelblau": himmelblau, "styblinski_tang": [(low, low)], "rosenbrock": [(1, 1)]}
    for name, places in wanted.items():
        found = sorted(map(tuple, np.atleast_2d(MODELS.get(name).lowest_places(rows))))
        worst = max(worst, off(found, places))
    return worst


@check(
    "Slope and curvature of all functions and activations",
    "Cauchy's integral over a circle in the complex plane, functions written in NumPy",
    "first and second derivative at 41 places",
    1e-12,
    "ε · largest value on the circle / radius², with a radius of 0.25",
    covers=(*(f"function {name}" for name in FUNCTIONS), *(f"activation {n}" for n in ACTIVATIONS)),
)
def _functions():
    def sigmoid(z):
        return 1 / (1 + np.exp(-z))

    smooth = {
        "atan": np.arctan, "cos": np.cos, "exp": np.exp, "ln": np.log, "log": np.log,
        "sigmoid": sigmoid, "sin": np.sin, "softplus": lambda z: np.log(1 + np.exp(z)),
        "sqrt": np.sqrt, "tan": np.tan, "tanh": np.tanh,
    }  # fmt: skip
    turn, radius, worst = np.exp(2j * np.pi * np.arange(64) / 64), 0.25, 0.0
    for name, function in smooth.items():
        x = np.linspace(0.6, 3, 41) if name in ("ln", "log", "sqrt") else np.linspace(-0.9, 0.9, 41)
        around = function(x[:, None] + radius * turn)
        first = (around * turn.conj()).mean(axis=1).real / radius
        second = 2 * (around * turn.conj() ** 2).mean(axis=1).real / radius**2
        script = Script(f"{name}(w)", ())
        program = Program(script.graph, script.end)
        _value, slopes = program.value_and_slopes({"w": x}, {"w"})
        worst = max(worst, off(slopes["w"], first))
        worst = max(worst, off(program.curvature({"w": x}, ("w",))[0][0], second))
    # Those with a corner are straight lines on both sides of it.
    for name, sides in {"abs": (-1, 1), "relu": (0, 1), "sign": (0, 0)}.items():
        script = Script(f"{name}(w)", ())
        x = np.array([-2.0, 3.0])
        slopes = Program(script.graph, script.end).value_and_slopes({"w": x}, {"w"})[1]
        worst = max(worst, off(np.broadcast_to(slopes.get("w", 0.0), 2), sides, least=1))
    return worst


# ---- Algorithms


class Bowl:
    """A cost that is a parabola over any count of weights: w A w / 2 − b w."""

    task = None

    def __init__(self, table, line):
        self.table, self.line = np.array(table, dtype=float), np.array(line, dtype=float)

    def calculate_cost(self, _data, w):
        return float(w @ self.table @ w / 2 - self.line @ w)

    def costs_at(self, _data, places):
        return np.array([self.calculate_cost(None, w) for w in places])

    def calculate_gradient_at_point(self, _data, w):
        return self.table @ w - self.line

    def calculate_hessian(self, _data, _w):
        return self.table


# Every number is a binary fraction, so that exact arithmetic begins at the same place.
TABLE, LINE, START = [[2.0, 0.5], [0.5, 1.0]], [1.0, -0.5], [1.5, -2.0]
BOWL = Bowl(TABLE, LINE)


def path(name, steps, model=BOWL, start=START, **settings):
    algorithm, memory_, w = ALGORITHMS.get(name)(settings), {}, np.array(start, dtype=float)
    places = [w]
    for step in range(steps):
        w = np.asarray(algorithm.step(model, None, w, step, memory_), dtype=float)
        places.append(w)
    return np.array(places)


def exact_slope(w):
    return [
        sum(Fraction(a) * v for a, v in zip(row, w, strict=True)) - Fraction(b)
        for row, b in zip(TABLE, LINE, strict=True)
    ]


@check(
    "Gradient descent, momentum, Nesterov",
    "the published rules in exact fractions",
    "40 steps on a parabola",
    1e-13,
    "40 steps of a few roundings each, and the bowl damps them",
    covers=("algorithm GradientDescent", "algorithm Momentum", "algorithm Nesterov"),
    short="its rule in exact fractions",
)
def _momentum():
    rate, worst = Fraction(1, 16), 0.0
    for name, kept in (("GradientDescent", 0), ("Momentum", 0.75), ("Nesterov", 0.75)):
        w, speed, kept_ = [Fraction(v) for v in START], [Fraction(0)] * 2, Fraction(kept)
        wanted = [START]
        for _ in range(40):
            ahead = [a + kept_ * v for a, v in zip(w, speed, strict=True)]
            slope = exact_slope(ahead if name == "Nesterov" else w)
            speed = [kept_ * v - rate * s for v, s in zip(speed, slope, strict=True)]
            w = [a + v for a, v in zip(w, speed, strict=True)]
            wanted.append([float(v) for v in w])
        given = {"momentum": kept} if kept else {}
        worst = max(worst, off(path(name, 40, learning_rate=float(rate), **given), wanted))
    return worst


@check(
    "SAM, AdaBelief, Lion, LAMB",
    "the rules of the papers (Foret 2021, Zhuang 2020, Chen 2023, You 2020), written anew",
    "30 steps on a parabola",
    1e-6,
    "LAMB: the paper adds 1e-6, the app 1e-8, to slopes of about 1",
    kind=METHOD,
    covers=("algorithm LAMB",),
    short="the rule of its paper, written a second time",
)
def _papers():
    table, line = np.array(TABLE), np.array(LINE)

    def slope(w):
        return table @ w - line

    def walk(rule):
        w, places = np.array(START), [START]
        for t in range(1, 31):
            w = rule(w, slope(w), t)
            places.append(w)
        return places

    def sam(w, g, _t):
        return w - 0.05 * slope(w + 0.1 * g / math.hypot(*g))

    m, s = np.zeros(2), np.zeros(2)

    def adabelief(w, g, t):
        nonlocal m, s
        m = 0.9 * m + 0.1 * g
        s = 0.999 * s + 0.001 * (g - m) ** 2 + 1e-16
        return w - 0.05 * (m / (1 - 0.9**t)) / (np.sqrt(s / (1 - 0.999**t)) + 1e-8)

    mean = np.zeros(2)

    def lion(w, g, _t):
        nonlocal mean
        push = np.sign(0.9 * mean + 0.1 * g)
        mean = 0.99 * mean + 0.01 * g
        return w - 0.03 * (push + 0.1 * w)

    m2, s2 = np.zeros(2), np.zeros(2)

    def lamb(w, g, t):
        nonlocal m2, s2
        m2, s2 = 0.9 * m2 + 0.1 * g, 0.999 * s2 + 0.001 * g * g
        r = (m2 / (1 - 0.9**t)) / (np.sqrt(s2 / (1 - 0.999**t)) + 1e-6)
        return w - 0.05 * math.hypot(*w) / math.hypot(*r) * r

    return max(
        off(path("SharpnessAware", 30, learning_rate=0.05, reach=0.1), walk(sam)),
        off(path("AdaBelief", 30, learning_rate=0.05), walk(adabelief)),
        off(path("Lion", 30, learning_rate=0.03, weight_decay=0.1), walk(lion)),
        off(path("LAMB", 30, learning_rate=0.05), walk(lamb)),
    )


@check(
    "FTRL-Proximal",
    "its definition (McMahan 2013): the lowest point of a sum over all steps, by bisection",
    "25 steps, 3 settings",
    1e-12,
    "25 steps of sums and roots",
)
def _ftrl():
    worst = 0.0
    for l1, l2 in ((0, 0), (0.4, 0), (0.7, 0.3)):
        rate, steady = 0.5, 1.0
        found = path("FTRL", 25, learning_rate=rate, steady=steady, l1=l1, l2=l2)
        for one in range(2):
            slopes = [BOWL.calculate_gradient_at_point(None, w)[one] for w in found[:-1]]
            root = np.sqrt(np.cumsum(np.square(slopes))) / rate
            holds = np.diff(root, prepend=0)
            for t in range(1, len(found)):
                # The start counts as if it had been reached: held by steady / rate, and by l2.
                pull, hold, been = sum(slopes[:t]), holds[:t], found[:t, one]
                low, high = -50.0, 50.0
                for _ in range(70):
                    middle = (low + high) / 2
                    rises = pull + (steady / rate + l2) * (middle - been[0])
                    rises += hold @ (middle - been) + l1 * np.sign(middle)
                    low, high = (low, middle) if rises > 0 else (middle, high)
                worst = max(worst, abs(high - found[t, one]) / 2)
    return worst


@check(
    "BFGS and L-BFGS",
    "the secant equation and the end after n steps on a parabola (Nocedal and Wright, 6.1)",
    "guess of the curvature after every step, 6 weights",
    1e-10,
    "ε times the condition of the curvature, 100, times the 36 numbers of the table",
    covers=("algorithm BFGS", "algorithm LBFGS"),
    short="the secant equation that every step has to fulfil",
)
def _secant():
    rng, worst = np.random.default_rng(0), 0.0
    ways = np.linalg.qr(rng.normal(size=(6, 6)))[0]
    bowl = Bowl(ways @ np.diag(np.geomspace(1, 100, 6)) @ ways.T, rng.normal(size=6))
    for name in ("BFGS", "LBFGS"):
        algorithm, known, w = ALGORITHMS.get(name)({}), {}, np.ones(6)
        for step in range(12):
            new = algorithm.step(bowl, None, w, step, known)
            moved, change = new - w, bowl.table @ (new - w)
            way, _known = algorithm.way(change, known)
            worst = max(worst, off(-way, moved))
            w = new
    return worst


@check(
    "Nelder–Mead",
    "scipy.optimize.minimize from the same triangle",
    "the lowest corner after each of 60 steps on Himmelblau",
    1e-13,
    "the same sums in the same order",
    covers=("algorithm NelderMead",),
    short="SciPy",
)
def _nelder_mead():
    from scipy.optimize import minimize

    model, start = MODELS.get("himmelblau"), np.array([-1.0, 2.0])
    found = path("NelderMead", 60, model, start, reach=1.0)
    corners, wanted = np.array([start, start + [1, 0], start + [0, 1]]), []

    def cost(w):
        return (w[0] ** 2 + w[1] - 11) ** 2 + (w[0] + w[1] ** 2 - 7) ** 2

    minimize(
        cost, start, method="Nelder-Mead", callback=lambda w: wanted.append(w.copy()),
        options={"initial_simplex": corners, "maxiter": 61, "xatol": 0, "fatol": 0},
    )  # fmt: skip
    return off(found[1:], wanted)


@check(
    "Simulated annealing",
    "Boltzmann's distribution: at an even heat T the mean height over a round bowl is T",
    "mean height over 24,000 steps",
    4.5,
    "standard errors, from the means of 40 parts; by chance beyond it 1 time in 15,000",
    kind=CHANCE,
    covers=("algorithm SimulatedAnnealing",),
    short="Boltzmann's distribution",
)
def _annealing():
    algorithm, known = ALGORITHMS.get("SimulatedAnnealing")({"cooling": 1, "heat": 0.6}), {}
    bowl, w, heights = Bowl(np.eye(2), [0, 0]), np.array([1.0, 0.0]), []
    for step in range(24_500):
        w = algorithm.step(bowl, None, w, step, known)
        heights.append(w @ w / 2)
    parts = np.reshape(heights[500:], (40, -1)).mean(axis=1)
    heat = 0.6 * known["usual"][0]
    return float(abs(parts.mean() - heat) / (parts.std(ddof=1) / np.sqrt(40)))


@check(
    "CMA-ES, differential evolution, genetic algorithm, particle swarm",
    "they only compare costs, so any rising function of the cost leaves the walk as it is",
    "25 steps on Himmelblau and on 10 + 2 · cost",
    0.0,
    "the walks must be the same bit by bit",
    covers=tuple(
        f"algorithm {n}"
        for n in ("CMAES", "DifferentialEvolution", "GeneticAlgorithm", "ParticleSwarm")
    ),
)
def _order_only():
    model = MODELS.get("himmelblau")
    other = SimpleNamespace(
        costs_at=lambda d, w: 10 + 2 * model.costs_at(d, w),
        calculate_cost=lambda d, w: 10 + 2 * model.calculate_cost(d, w),
        view=model.view,
    )
    names = ("CMAES", "DifferentialEvolution", "GeneticAlgorithm", "ParticleSwarm")
    return max(off(path(n, 25, model, [-1, 2]), path(n, 25, other, [-1, 2])) for n in names)


@check(
    "Bayesian optimisation",
    "GaussianProcessRegressor of scikit-learn (Matérn 5/2) and the normal distribution of SciPy",
    "guess, doubt and chance at 200 places",
    1e-8,
    "ε / 1e-6, the number that keeps the table solvable, times 12 places, and a root of it",
    covers=("algorithm BayesianSearch",),
    short="scikit-learn",
    part="the Gaussian process",
    rest="Where it looks next is not compared.",
)
def _bayesian():
    from scipy.stats import norm
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern

    rng = np.random.default_rng(1)
    places, heights, wanted = (
        rng.uniform(-1, 1, (12, 2)),
        rng.normal(size=12),
        rng.uniform(-1, 1, (200, 2)),
    )
    there = GaussianProcessRegressor(Matern(0.35, nu=2.5), alpha=1e-6, optimizer=None)
    middle, wide = there.fit(places, heights).predict(wanted, return_std=True)
    guess, doubt = _guess(places, heights, wanted)
    line = np.linspace(-6, 6, 200)
    return max(off(guess, middle), off(doubt, wide), off(_below(line), norm.cdf(line)))


@check(
    "Muon, Adam, AdamW, LAMB and SAM for networks",
    "scipy.linalg.polar, and the rules of the papers layer by layer",
    "5 steps of a network with 2 layers",
    1e-6,
    "LAMB: the paper adds 1e-6, the app 1e-8, to slopes of about 1",
    kind=METHOD,
    covers=tuple(
        f"optimizer {n}" for n in ("muon", "adam", "adamw", "lamb", "sam", "sgd", "momentum")
    ),
    short="the rule of its paper, layer by layer",
)
def _network_steps():
    from scipy.linalg import polar

    net = Net((4, 3), ACTIVATIONS["tanh"])
    rng = np.random.default_rng(0)
    start, line = rng.normal(size=net.count), rng.normal(size=net.count)
    bend = rng.uniform(0.5, 2, net.count)

    def slope(w):
        return bend * w - line

    def layers(numbers):
        return [part for pair in net.parts(numbers) for part in pair]

    def follow(name):
        w, before, mean, size, worst = start.copy(), 0.0, 0.0, 0.0, 0.0
        steps = Steps(Plan((4, 3), optimizer=name, rate=0.05, penalty=0), net, 10)
        for t in range(1, 6):
            g = slope(w)
            before = {"momentum": 0.9, "muon": 0.95}.get(name, 0) * before + g
            mean, size = 0.9 * mean + 0.1 * g, 0.999 * size + 0.001 * g * g
            step = mean / (1 - 0.9**t) / (np.sqrt(size / (1 - 0.999**t)) + 1e-8)
            if name in ("sgd", "momentum"):
                step = before
            elif name == "sam":
                step = slope(w + 0.05 * g / np.sqrt(g @ g))
            elif name == "lamb":
                step = mean / (1 - 0.9**t) / (np.sqrt(size / (1 - 0.999**t)) + 1e-6)
                for a, b in zip(layers(w), layers(step), strict=True):
                    b *= np.sqrt((a * a).sum() / (b * b).sum())
            elif name == "muon":
                step = 0.95 * before + g
                for part in layers(step):
                    if part.ndim == 2:
                        rows, columns = part.shape
                        part[:] = polar(part)[0] * max(1, columns / rows) ** 0.5
            found = steps(w, slope)
            worst, w = max(worst, off(found, w - 0.05 * step)), found
        return worst

    return max(follow(n) for n in ("sgd", "momentum", "sam", "adam", "adamw", "lamb", "muon"))


# ---- Agents


# ---- Labs


def settings_of(lab, method, **changes):
    dials = (*LABS[lab].settings, *LABS[lab].methods[method].settings)
    usual = {d.name: d.value if isinstance(d, Dial) else next(iter(d.options)) for d in dials}
    return SimpleNamespace(**(usual | changes))


@check(
    "LSTM and GRU",
    "the equations of Hochreiter and Schmidhuber with a forget gate, and of Cho, number by number",
    "states over 12 moments",
    1e-13,
    "12 moments of sums over 6 numbers",
    covers=("lab memory lstm", "lab memory gru", "lab memory rnn"),
)
def _memory():
    def bent(z):
        return 1 / (1 + math.exp(-z))

    rng, size, worst = np.random.default_rng(4), 5, 0.0
    x = rng.normal(size=(3, 12))
    nets = {n: kind(size, rng) for n, kind in
            (("lstm", memory.Lstm), ("gru", memory.Gru), ("rnn", memory.Plain))}  # fmt: skip
    for name, net in nets.items():
        states = net.read(x)[1]
        table, shift = net.weights[0].data, net.weights[1].data
        for row in range(3):
            h, c = [0.0] * size, [0.0] * size
            for t in range(12):

                def told(k, h=h, row=row, t=t, table=table, shift=shift):
                    return (
                        x[row, t] * table[0, k]
                        + shift[k]
                        + sum(h[j] * table[1 + j, k] for j in range(size))
                    )

                if name == "lstm":
                    let, keep, out, new = (
                        [told(g * size + k) for k in range(size)] for g in range(4)
                    )
                    c = [
                        bent(keep[k]) * c[k] + bent(let[k]) * math.tanh(new[k]) for k in range(size)
                    ]
                    h = [bent(out[k]) * math.tanh(c[k]) for k in range(size)]
                elif name == "gru":
                    part, fresh = net.fresh[0].data, net.fresh[1].data
                    renew = [bent(told(k)) for k in range(size)]
                    reset = [bent(told(size + k)) for k in range(size)]
                    new = [
                        math.tanh(x[row, t] * part[0, k] + fresh[k] + sum(
                            reset[j] * h[j] * part[1 + j, k] for j in range(size)))
                        for k in range(size)
                    ]  # fmt: skip
                    h = [renew[k] * new[k] + (1 - renew[k]) * h[k] for k in range(size)]
                else:
                    h = [math.tanh(told(k)) for k in range(size)]
                worst = max(worst, off(states[row, t], h, least=1))
    return worst


@check(
    "Variational autoencoder",
    "the integral of p · log(p / q) with SciPy",
    "distance of the codes from noise",
    1e-9,
    "quad is asked for 1e-10",
    covers=("lab making vae",),
)
def _vae():
    from scipy.integrate import quad
    from scipy.stats import norm

    rng = np.random.default_rng(2)
    coder, x = Coder(2, 6, rng), rng.normal(size=(4, 2))
    apart = float(coder.loss(x, np.zeros((4, 2)), 0.3)[1].data)
    told, total = coder.into(x).data, 0.0
    for middle, wide in zip(told[:, :2].ravel(), told[:, 2:].ravel(), strict=True):
        p, q = norm(middle, math.exp(2 * math.tanh(wide))), norm(0, 1)
        ends = (middle - 12 * p.std(), middle + 12 * p.std())
        total += quad(
            lambda z, p=p, q=q: p.pdf(z) * (p.logpdf(z) - q.logpdf(z)), *ends,
            epsabs=1e-11, epsrel=1e-10, limit=200, points=[middle],
        )[0]  # fmt: skip
    return off([apart], [total / 4])


@check(
    "UMAP",
    "scipy.optimize.least_squares, as the authors do it",
    "a and b of the curve 1 / (1 + a d²ᵇ), 4 settings",
    5e-4,
    "ten lines of the last grid of the search, which lie 5e-5 apart, for a diagonal valley",
    kind=METHOD,
    covers=("lab dimensions umap",),
    short="SciPy",
    part="the curve of its ties",
    rest="The picture is not compared.",
)
def _umap():
    from scipy.optimize import least_squares

    d, worst = np.linspace(0, 3, 300), 0.0
    for least in (0.0, 0.1, 0.4, 0.8):
        wish = np.where(d <= least, 1, np.exp(least - d))
        there = least_squares(
            lambda v, wish=wish: 1 / (1 + v[0] * d ** (2 * v[1])) - wish, [1.0, 1.0],
            xtol=1e-14, ftol=1e-14, gtol=1e-14, bounds=(1e-6, np.inf),
        )  # fmt: skip
        worst = max(worst, *(abs(np.array(dimensions.fall(least)) / there.x - 1)))
    return float(worst)


def guesses(method, s):
    """What a method of the tracking lab says at every moment, before it is drawn."""
    kept, draw = [], tracking._frames
    tracking._frames = lambda _s, _way, _seen, steps: iter([kept.extend(one[0] for one in steps)])
    try:
        list(method(s))
    finally:
        tracking._frames = draw
    return np.array(kept)


@check(
    "Hidden Markov model",
    "forward algorithm over all 1600 fields as one long list, in logarithms",
    "expected place at 40 moments, with wrong and missing sightings",
    1e-11,
    "40 products of tables with rows that add up to 1",
    covers=("lab tracking hidden",),
    short="the forward algorithm over all 1600 fields",
)
def _hidden():
    from scipy.special import logsumexp

    s = settings_of("tracking", "hidden", moments=40, hidden=0.2, wild=0.1)
    _way, seen = tracking.make(s)
    n = tracking.FIELDS
    line = (np.arange(n) + 0.5) / n * 4 - 2
    move = np.exp(-((line[:, None] - line) ** 2) / 2 / s.stride**2)
    move /= move.sum(axis=1, keepdims=True)
    every, places = np.kron(move, move), np.array(list(product(line, line)))
    belief, wanted = np.full(n * n, -2 * math.log(n)), []
    for t, sight in enumerate(seen):
        if t:
            with np.errstate(divide="ignore"):
                belief = np.log(np.exp(belief) @ every)
        if not np.isnan(sight).any():
            far = ((places - sight) ** 2).sum(axis=1)
            wide = 2 * s.believed**2
            fit = (1 - s.doubt) * np.exp(-far / wide) / (math.pi * wide) + s.doubt / 16
            belief = belief + np.log(fit + 1e-300)
        belief = belief - logsumexp(belief)
        wanted.append(np.exp(belief) @ places)
    return off(guesses(tracking.hidden, s), wanted)


@check(
    "Particle filter",
    "one large Gaussian: the exact answer when no sighting is wrong",
    "expected place at 25 moments, mean of 40 seeds",
    5.0,
    "standard errors; 50 numbers, by chance beyond it 1 time in 1,600",
    kind=CHANCE,
    covers=("lab tracking particles",),
    short="the exact Gaussian answer",
)
def _particles():
    s = settings_of("tracking", "particles", moments=25, hidden=0.2, wild=0, doubt=0)
    # With this much chance in the way, a mistake in how the guesses move shows.
    s.particles, s.nimble, s.believed = 2000, 0.2, 0.2
    _way, seen = tracking.make(s)
    found = []
    for seed in range(40):
        s.seed = seed
        found.append(guesses(tracking.particles, s))
    # Start, speed at the start and every push are independent normal numbers with these widths.
    # The first sighting is used twice: for the start and as a sighting.
    count = len(seen)
    wide = np.concatenate([[s.believed, 0.15], np.full(count - 1, s.nimble)])
    parts = np.zeros((count, count + 1))
    parts[:, 0], parts[:, 1] = 1, np.arange(count)
    for t, push in product(range(count), range(1, count)):
        if push <= t:
            parts[t, push + 1] = t - push + 0.5
    cover, wanted = parts @ np.diag(wide**2) @ parts.T, np.empty((count, 2))
    for t in range(count):
        known = [k for k in range(t + 1) if not np.isnan(seen[k]).any()]
        table = cover[np.ix_(known, known)] + s.believed**2 * np.eye(len(known))
        wanted[t] = seen[0] + cover[t, known] @ np.linalg.solve(table, seen[known] - seen[0])
    found = np.array(found)
    error = found.std(axis=0, ddof=1) / np.sqrt(len(found))
    return float((np.abs(found.mean(axis=0) - wanted) / error).max())


@check(
    "Exponential smoothing",
    "the equations of Holt and Winters with level, slope and season, number by number",
    "surprises, level, slope and season, 3 settings",
    1e-12,
    "60 moments of a few sums each",
    covers=("lab forecast smoothing",),
    short="the equations of Holt and Winters",
)
def _holt_winters():
    rng, season = np.random.default_rng(7), forecast.SEASON
    y, worst = np.cumsum(rng.normal(size=60)) + np.tile(rng.normal(size=season), 60)[:60], 0.0
    many = np.array([[0.4, 0.1, 0.2], [0.9, 0.5, 0.05], [0.1, 0.0, 0.7]])
    level_, slope_, season_, missed_ = forecast.smooth(y, many)
    for k, (alpha, beta, gamma) in enumerate(many):
        first, second = np.mean(y[:season]), np.mean(y[season : 2 * season])
        slope = (second - first) / season
        middle = first - slope * (season - 1) / 2
        parts = [y[j] - (middle + slope * j) for j in range(season)]
        level, missed = middle + slope * (season - 1), []
        for t in range(season, 60):
            old, before = parts[t - season], level + slope
            missed.append(y[t] - before - old)
            # Textbook form: b* = beta / alpha and gamma* = gamma / (1 - alpha).
            new = alpha * (y[t] - old) + (1 - alpha) * before
            parts.append(gamma / (1 - alpha) * (y[t] - new) + (1 - gamma / (1 - alpha)) * old)
            slope = beta / alpha * (new - level) + (1 - beta / alpha) * slope
            level = new
        last = [0.0] * season
        for t in range(60 - season, 60):
            last[t % season] = parts[t]
        found = [level_[k], slope_[k], *season_[k], *missed_[k]]
        worst = max(worst, off(found, [level, slope, *last, *missed]))
    return worst


@check(
    "Forecast with a line and waves",
    "a line and one number for every place in the season, solved with the pseudoinverse of NumPy",
    "forecasts and their standard errors with all 6 waves, 48 moments",
    1e-10,
    "ε times the squared condition of the table, about 100, times 48 rows",
    covers=("lab forecast regression",),
    short="an exact fit with NumPy",
    part="forecasts and their errors",
)
def _regression():
    kept, draw, season = [], forecast._frames, forecast.SEASON
    forecast._frames = lambda _s, method: iter([kept.append(method)])
    try:
        list(forecast.regression(settings_of("forecast", "regression", waves=6)))
    finally:
        forecast._frames = draw
    y = np.cumsum(np.random.default_rng(9).normal(size=48))
    found, unsure = kept[0](y, 10)[:2]

    def table(t):
        return np.column_stack([t, t[:, None] % season == np.arange(season)]).astype(float)

    solve, new = np.linalg.pinv(table(np.arange(48))), table(np.arange(48, 58))
    left = y - table(np.arange(48)) @ (solve @ y)
    spread = left @ left / (48 - season - 1)
    wide = np.sqrt(spread * (1 + ((new @ solve) ** 2).sum(axis=1)))
    return max(off(found, new @ solve @ y), off(unsure, wide))


# ---- Distances


@check(
    "Distance between two clouds of points",
    "scipy.stats.wasserstein_distance, for every side on its own",
    "sliced Wasserstein distance, and the floor",
    1e-6,
    "the app adds in single precision: 6e-8, times the size of the numbers",
    covers=("score distance",),
)
def _distance():
    from scipy.stats import wasserstein_distance

    shape = Shape("heart", noise=0.05)
    judge = Judge(shape, 60, 3)
    cloud = np.random.default_rng(8).normal(size=(60, 2))
    angle = np.arange(SIDES) * np.pi / SIDES
    sides = np.stack([np.cos(angle), np.sin(angle)])
    rng = np.random.default_rng([3, 5])
    real = [shape.points(60, rng) for _ in range(20)]
    seen, real = cloud @ sides, [one @ sides for one in real]

    def apart(a, b):
        return np.mean([wasserstein_distance(a[:, k], b[:, k]) for k in range(SIDES)])

    floor = np.mean([apart(real[0], one) for one in real[1:]])
    wanted = [np.mean([apart(seen, one) for one in real]), floor]
    return off([judge.distance(cloud), judge.floor[0]], wanted)


@check(
    "Mean of a trembling walk (averaged SGD)",
    "the mean of all places of plain stochastic descent, from NumPy",
    "300 steps",
    1e-12,
    "a running mean instead of one sum: ε for each of 300 steps",
    covers=("algorithm AveragedSGD",),
    short="the mean of all places of the plain walk",
)
def _averaged():
    from services import DataService

    data = DataService().generate("curve", seed=1)
    model, places = MODELS.get("curve_regression"), {}
    for name in ("StochasticGradientDescent", "AveragedSGD"):
        given = {"begin": 20} if name == "AveragedSGD" else {}
        algorithm, known, w, places[name] = ALGORITHMS.get(name)(given), {}, np.array([2.0, -1]), []
        for step in range(300):
            w = algorithm.step(model, data, w, step, known)
            places[name].append(w)
    plain = np.array(places["StochasticGradientDescent"])
    wanted = [plain[t] if t < 20 else plain[20 : t + 1].mean(axis=0) for t in range(300)]
    return off(places["AveragedSGD"], wanted)


def himmelblau(x, y):
    return (x * x + y - 11) ** 2 + (x + y * y - 7) ** 2


@check(
    "AdaGrad, RMSProp, Adadelta, Rprop, Adam, AdamW, Nadam, AMSGrad, Adamax, RAdam, momentum",
    "recorded walks of PyTorch 2.16, in double precision",
    "the place after 40 steps on Himmelblau",
    1e-9,
    "Adamax and RAdam add their tiny number, 1e-8, at another place than PyTorch",
    kind=METHOD,
    covers=tuple(f"algorithm {n}" for n in PYTORCH),
    short="PyTorch 2.16",
)
def _pytorch():
    model = MODELS.get("himmelblau")
    return max(
        off(path(name, 40, model, [-1, 2], **settings)[-1], there)
        for name, (settings, there) in PYTORCH.items()
    )


# The same for rules that PyTorch does not have. `record_references.py` writes them.
OPTIMIZERS = {
    "AdaBelief": ({"learning_rate": 0.05}, [-2.8636066760607886, 3.099774374492724]),
    "Lion": (
        {"learning_rate": 0.03, "weight_decay": 0.1},
        [-2.0191556309323535, 2.9059161163843066],
    ),
    "SharpnessAware": (
        {"learning_rate": 0.005, "reach": 0.1},
        [-2.803540357621499, 3.148946636212824],
    ),
    "FTRL": (
        {"learning_rate": 0.5, "steady": 1.0, "l1": 0.1, "l2": 0.1},
        [-2.8051180869202894, 3.1313125182476758],
    ),
}


@check(
    "AdaBelief, Lion, SAM, FTRL",
    "recorded walks of pytorch-optimizer 4.1.2, in double precision",
    "the place after 40 steps on Himmelblau",
    1e-8,
    "AdaBelief adds its tiny number at another place; SAM divides by the length plus 1e-12",
    kind=METHOD,
    covers=tuple(f"algorithm {n}" for n in OPTIMIZERS),
    short="pytorch-optimizer 4.1",
)
def _optimizers():
    model = MODELS.get("himmelblau")
    return max(
        off(path(name, 40, model, [-1, 2], **settings)[-1], there)
        for name, (settings, there) in OPTIMIZERS.items()
    )


@check(
    "Steepest descent, coordinate descent",
    "on a parabola the best length of a step is a fraction, and one number after the other is the "
    "method of Gauss and Seidel",
    "12 steps",
    1e-13,
    "on a parabola the slope along a line is straight, so the search ends in its lowest point",
    covers=("algorithm SteepestDescent", "algorithm CoordinateDescent"),
    short="exact steps on a parabola",
)
def _along():
    w, steep = [Fraction(v) for v in START], [START]
    for _ in range(12):
        g = exact_slope(w)
        bent = sum(
            a * Fraction(t) * b
            for a, row in zip(g, TABLE, strict=True)
            for t, b in zip(row, g, strict=True)
        )
        much = sum(v * v for v in g) / bent
        w = [a - much * v for a, v in zip(w, g, strict=True)]
        steep.append([float(v) for v in w])
    w, turns = [Fraction(v) for v in START], [START]
    for k in range(12):
        one = k % 2
        w[one] -= exact_slope(w)[one] / Fraction(TABLE[one][one])
        turns.append([float(v) for v in w])
    return max(off(path("SteepestDescent", 12), steep), off(path("CoordinateDescent", 12), turns))


@check(
    "Conjugate gradient",
    "the lowest point of a parabola from numpy.linalg.solve: it has to be "
    "reached after as many steps as weights",
    "2 weights after 2 steps, both kinds",
    1e-13,
    "on a parabola the slope along a line is straight, so the search ends in its lowest point",
    covers=("algorithm ConjugateGradient",),
    short="the exact end after two steps on a parabola",
)
def _conjugate():
    there = np.linalg.solve(TABLE, LINE)
    return max(
        off(path("ConjugateGradient", 2, kind=kind)[-1], there) for kind in ("polak", "fletcher")
    )


@check(
    "Newton's method",
    "Newton's rule on Himmelblau in exact fractions",
    "5 steps from (3.5, 2.5)",
    1e-13,
    "each step halves the wrong digits of the one before, so only the last rounding stays",
    covers=("algorithm Newton",),
    short="its rule in exact fractions",
)
def _newton():
    w, wanted = [Fraction(7, 2), Fraction(5, 2)], [[3.5, 2.5]]
    for _ in range(5):
        x, y = w
        a, b = x * x + y - 11, x + y * y - 7
        g = [4 * x * a + 2 * b, 2 * a + 4 * y * b]
        h = [[12 * x * x + 4 * y - 42, 4 * x + 4 * y], [4 * x + 4 * y, 4 * x + 12 * y * y - 26]]
        size = h[0][0] * h[1][1] - h[0][1] * h[1][0]
        w = [
            x - (h[1][1] * g[0] - h[0][1] * g[1]) / size,
            y - (h[0][0] * g[1] - h[1][0] * g[0]) / size,
        ]
        # 40 digits are enough, and keep the fractions short.
        w = [Fraction(round(v * 10**40), 10**40) for v in w]
        wanted.append([float(v) for v in w])
    return off(path("Newton", 5, MODELS.get("himmelblau"), [3.5, 2.5]), wanted)


@check(
    "Trust region: the step",
    "the bend that puts the step on the edge of the circle (Moré and Sorensen), from "
    "scipy.optimize.brentq",
    "200 parabolas, a third of them bowls",
    1e-9,
    "brentq is asked for 1e-14, which is divided by how fast the length changes with the bend",
    covers=("algorithm TrustRegion",),
    short="the exact step, found with SciPy",
)
def _trust():
    from scipy.optimize import brentq

    rng, worst = np.random.default_rng(5), 0.0
    for k in range(200):
        half, slope, radius = rng.normal(size=(3, 3)), rng.normal(size=3), rng.uniform(0.2, 2)
        table = half @ half.T if k % 3 == 0 else half + half.T
        least = np.linalg.eigvalsh(table)[0]

        def long(bend, table=table, slope=slope):
            return np.linalg.norm(np.linalg.solve(table + bend * np.eye(3), slope))

        inside = least > 0 and long(0) <= radius
        low = max(-least, 0)
        bend = 0 if inside else brentq(
            lambda b, r=radius: 1 / r - 1 / long(b), low + 1e-9, low + 1e6, xtol=1e-14, rtol=1e-14
        )  # fmt: skip
        wanted = -np.linalg.solve(table + bend * np.eye(3), slope)
        worst = max(worst, off(_lowest_inside(slope, table, radius), wanted))
    return worst


@check(
    "Stochastic gradient descent",
    "its rule in exact fractions, on the rows that a step says it reads; every epoch reads each "
    "row once",
    "39 steps, 3 epochs of 200 rows",
    1e-12,
    "a mean over 16 rows in every step, and the bowl damps the errors",
    covers=("algorithm StochasticGradientDescent",),
    short="its rule in exact fractions on the same rows",
)
def _stochastic():
    from services import DataService

    data = DataService().generate("line", seed=2, samples=200)
    model, algorithm = (
        MODELS.get("linear_regression"),
        ALGORITHMS.get("StochasticGradientDescent")({"learning_rate": 0.0625}),
    )
    x, y = ([Fraction(float(v)) for v in side] for side in (data.x, data.y))
    w, exact, wanted, found, read = np.array(START), [Fraction(v) for v in START], [], [], []
    for step in range(39):
        rows = algorithm.rows(data, step)
        read += rows.tolist()
        miss = [exact[0] + exact[1] * x[i] - y[i] for i in rows]
        slope = [
            sum(miss) / len(rows),
            sum(m * x[i] for m, i in zip(miss, rows, strict=True)) / len(rows),
        ]
        exact = [Fraction(float(v - s / 16)) for v, s in zip(exact, slope, strict=True)]
        w = algorithm.step(model, data, w, step, {})
        found.append(w)
        wanted.append([float(v) for v in exact])
    epochs = np.sort(np.reshape(read, (3, 200)), axis=1)
    assert (epochs == np.arange(200)).all()
    return off(found, wanted)


class Hill:
    def __init__(self, height):
        self.height = height

    def costs_at(self, _data, places):
        return self.height(*np.asarray(places).T)


@check(
    "CMA-ES",
    "recorded steps of `purecma` (pycma 4.6.0), by the author of the method, with the width by the "
    "formula of his tutorial",
    "middle, width and shape of the cloud after 30 steps in three directions, with the same draws",
    1e-9,
    "30 steps of a few roundings, each of them made larger by the steep valley",
    covers=("algorithm CMAES",),
    short="the program of its author (pycma 4.6)",
)
def _hansen():
    from test_outside import HANSEN, cloud_of_hansen

    found = cloud_of_hansen()
    return max(off(found[name], np.atleast_1d(HANSEN[name])) for name in HANSEN)


@check(
    "Particle swarm",
    "recorded steps of scikit-opt 0.6.6",
    "best place and middle of 12 points after 10 and 30 steps, with the same draws",
    1e-11,
    "30 steps of a few roundings each",
    covers=("algorithm ParticleSwarm",),
    short="scikit-opt 0.6",
)
def _swarm():
    from test_outside import SWARM, flight

    found = flight()
    return max(off(found[step], SWARM[step]) for step in SWARM)


def heights_after(name, steps, seeds, **settings):
    """The logarithm of the lowest cost that a group has found, for many seeds."""
    algorithm, hill, found = ALGORITHMS.get(name), Hill(himmelblau), []
    for seed in range(seeds):
        one, known, w = algorithm({"seed": seed, **settings}), {}, np.zeros(2)
        for step in range(steps):
            w = one.step(hill, None, w, step, known)
        found.append(math.log(himmelblau(*w)))
    return np.array(found)


def apart(one, mean, error):
    return abs(one.mean() - mean) / math.hypot(one.std(ddof=1) / math.sqrt(len(one)), error)


@check(
    "Differential evolution",
    "differential_evolution of SciPy (rand1bin), with the same settings and first groups",
    "mean logarithm of the lowest cost after 12 generations on Himmelblau, 400 runs each",
    4.5,
    "standard errors; by chance beyond it 1 time in 150,000",
    kind=CHANCE,
    covers=("algorithm DifferentialEvolution",),
    short="SciPy over 400 runs",
)
def _differential():
    from scipy.optimize import differential_evolution

    theirs = []
    for seed in range(400):
        rng = np.random.default_rng([9, seed])
        first = 2 * rng.uniform(-1, 1, (12, 2))
        first[0] = 0
        end = differential_evolution(
            lambda w: himmelblau(*w), [(-50, 50)] * 2, strategy="rand1bin", maxiter=12, tol=0,
            atol=-1, mutation=0.7, recombination=0.9, init=first, polish=False,
            updating="deferred", rng=rng,
        )  # fmt: skip
        theirs.append(math.log(end.fun))
    ours = heights_after("DifferentialEvolution", 12, 400)
    return apart(ours, np.mean(theirs), np.std(theirs, ddof=1) / 20)


@check(
    "Genetic algorithm",
    "recorded runs of DEAP 1.4.4 with the same parts: the lower of two, a blend, a Gaussian "
    "change, "
    "and the best one stays",
    "mean logarithm of the lowest cost after 20 generations on Himmelblau, 1500 runs",
    4.5,
    "standard errors; by chance beyond it 1 time in 150,000",
    kind=CHANCE,
    covers=("algorithm GeneticAlgorithm",),
    short="DEAP 1.4 over 1500 runs",
)
def _genetic():
    from test_outside import BREEDING

    return apart(heights_after("GeneticAlgorithm", 20, 1500), *BREEDING)


# ---- NIST, with files that are not a part of this repository

NONLINEAR = {
    "Misra1a": "b1*(1-exp(-b2*x))",
    "Thurber": "(b1+b2*x+b3*x^2+b4*x^3)/(1+b5*x+b6*x^2+b7*x^3)",
    "MGH17": "b1+b2*exp(-x*b4)+b3*exp(-x*b5)",
    "Lanczos3": "b1*exp(-b2*x)+b3*exp(-b4*x)+b5*exp(-b6*x)",
    "Eckerle4": "(b1/b2)*exp(-0.5*((x-b3)/b2)^2)",
    "Hahn1": "(b1+b2*x+b3*x^2+b4*x^3)/(1+b5*x+b6*x^2+b7*x^3)",
    "MGH09": "b1*(x^2+x*b2)/(x^2+x*b3+b4)",
    "Rat43": "b1/((1+exp(b2-b3*x))^(1/b4))",
    "BoxBOD": "b1*(1-exp(-b2*x))",
    "Gauss1": "b1*exp(-b2*x)+b3*exp(-(x-b4)^2/b5^2)+b6*exp(-(x-b7)^2/b8^2)",
}


def nist(folder: Path, name: str) -> dict:
    """What the playground makes of a nonlinear data set, next to the certified values.

    `cost`: how far the cost at the certified weights is off the certified one. `weights`: for both
    starts of NIST how far the end of the trust region algorithm is off, after at most 1500 steps.
    """
    from services.playground import walks
    from services.playground.own_data import Rows
    from services.playground.own_model import Formulas, OwnModel

    lines = (folder / f"{name}.dat").read_text().splitlines()
    starts, certified = [], []
    for line in lines[:60]:
        parts = line.replace("=", " ").split()
        if len(parts) == 5 and parts[0] == f"b{len(starts) + 1}":
            starts.append([float(v) for v in parts[1:3]])
            certified.append(float(parts[3]))
        elif line.startswith("Residual Sum of Squares:"):
            squares = float(parts[4])
    y, x = np.array([line.split() for line in lines[60:] if line.strip()], dtype=float).T
    rows, names = Rows({"x": x}, y, None), tuple(f"b{k + 1}" for k in range(len(starts)))
    model = OwnModel(Formulas(NONLINEAR[name], "(p - y)^2", ("x",)), names, {})
    wanted = np.array(certified)
    ends = [
        walks.run(model, rows, rows, [("TrustRegion", {})], np.array(start), 1500)[0]["path"][-1]
        for start in zip(*starts, strict=True)
    ]
    return {
        "cost": abs(model.calculate_cost(rows, wanted) * len(x) / squares - 1),
        "weights": [float(np.abs(end / wanted - 1).max()) for end in ends],
    }


# ---- Networks against PyTorch. `pytorch_cases.py` has both sides, `record_pytorch.py` its numbers.

NOT_THE_END = "Where a training ends is not compared."
LAYERS = "a few rounded sums per value; both sides add up in another order"
SMALL = "the app adds a tiny number to a root, or ends a search for a slope at a small distance"


def _torch(name, method, quantity, covers, part, tolerance=1e-11, why=LAYERS, rest=NOT_THE_END):
    @check(
        method,
        "recorded numbers of PyTorch 2.16, with its own slopes (autograd)",
        quantity,
        tolerance,
        why,
        kind=ROUNDING if why is LAYERS else METHOD,
        covers=covers,
        short="PyTorch 2.16",
        part=part,
        rest=rest,
    )
    def _measure():
        return off(numbers(CASES[name]()[1]), PYTORCH_NUMBERS[name])


def _labs(lab, *methods):
    return tuple(f"lab {lab} {method}" for method in methods)


NET = "the network and its slopes"
ANSWERS = "answers, and the slope of the loss in every weight"
_torch("rnn", "Plain network with a memory", ANSWERS, _labs("memory", "rnn"), NET)
_torch("lstm", "LSTM", ANSWERS, _labs("memory", "lstm"), NET)
_torch("gru", "GRU, as Cho and others wrote it", ANSWERS, _labs("memory", "gru"), NET)
_torch(
    "flat",
    "Networks that are cut, held, fooled, taught or asked",
    "answers, and the slope in every weight and every input",
    (
        *_labs("forgetting", "plain", "same", "path", "kept", "answers", "together"),
        *_labs("pruning", "size", "slope", "chance", "neurons", "ticket", "fresh"),
        *_labs("asking", "unsure", "voices", "far", "mixed", "chance"),
        *_labs("fooled", "chance"),
    ),
    NET,
)
_torch(
    "harm",
    "Optimal brain damage, and the table of Fisher",
    "harm of every cut, and all bends of a softmax loss",
    (*_labs("pruning", "harm"), *_labs("forgetting", "important", "table")),
    "how much every weight matters",
)
_torch(
    "fooled",
    "Adversarial examples",
    "the direction that hurts the most, for 6 pictures",
    _labs("fooled", "small", "once", "another", "dots"),
    "the direction that fools it most",
)
_torch(
    "realnvp",
    "RealNVP",
    "how likely 6 points are, with the determinant of all derivatives",
    _labs("making", "flow"),
    "how likely every point is",
)
_torch(
    "vae",
    "Variational autoencoder: training",
    "both parts of the loss, and their slope in every weight",
    _labs("making", "vae"),
    NET,
)
_torch(
    "denoiser",
    "The network of the diffusion model",
    ANSWERS,
    ("page diffusion",),
    NET,
)
_torch(
    "rivals",
    "GAN: classic, saturating, and WGAN with a penalty",
    "losses of both sides, their slopes, and the slope of the penalty",
    ("page gan",),
    "both networks, their losses and slopes",
    1e-7,
    SMALL,
)
_torch(
    "alike",
    "SimCLR, t-SimCNE, VICReg",
    "loss, and its slope in every place",
    _labs("alike", "circle", "plane", "spread"),
    "the loss and its slopes",
    1e-7,
    SMALL,
)
_torch(
    "lesson",
    "A student that learns from soft answers",
    "slope of the divergence at a heat of 4",
    _labs("teacher", "answers", "more", "names", "numbers"),
    "what the student learns from",
)
_torch(
    "maml",
    "MAML, first order and with second derivatives",
    "slope after one step of learning, and through it",
    _labs("quick", "maml", "first", "reptile", "average", "none"),
    "the slope through a step of learning",
    1e-7,
    SMALL,
)
_torch("ties", "Graph network", ANSWERS, _labs("ties", "convolution"), NET)
_torch(
    "equations",
    "Networks for equations",
    "values, first and second derivatives, and slopes through all of them",
    (
        "page physics",
        *_labs("astray", "at_once", "longer", "moving"),
        *_labs("family", "together", "alone", "copied"),
        *_labs("doubt", "bayes", "many", "free"),
        *_labs("energy", "ordinary", "keeper"),
    ),
    "the network, its derivatives and its slopes",
)
_torch("deeponet", "DeepONet", ANSWERS, _labs("operator", "deep"), NET)
_torch(
    "flowing",
    "Neural ODE and a residual network",
    "where 5 points end, and the slope through all steps",
    _labs("flow", "flow", "jumps"),
    NET,
)
_torch("curve", "The small network of the first page", ANSWERS, (), NET)
_torch(
    "adafactor",
    "Adafactor for networks",
    "12 steps",
    ("optimizer adafactor",),
    "the steps. The published rate also grows with the length of a layer, which is left out here",
    rest="",
)


# ---- Agents of the lab world, and machines that pay by chance


@check(
    "Filling a table one place at a time",
    "least squares for each row and each column (`numpy.linalg.lstsq`)",
    "what a pass changes there, as a part of what it changes at the beginning",
    1e-3,
    "the numbers of a row move on while the pass goes on; that grows with the rate, 1e-5",
    kind=METHOD,
    covers=("lab tables one_by_one",),
    short="least squares with NumPy",
    part="where it comes to rest",
)
def _one_by_one():
    """Where every row and column is the best one for the others, a pass must change nothing."""
    s = settings_of("tables", "one_by_one", rate=1e-5, epochs=1, price=0.4)
    rng, passes = np.random.default_rng(3), []
    seen, known = rng.normal(size=(tables.ROWS, tables.COLUMNS)), None
    known = rng.random(seen.shape) < 0.6

    def fitted(other, mine, right):
        table = np.vstack([other[mine], np.sqrt(s.price) * np.eye(s.numbers)])
        return np.linalg.lstsq(table, np.append(right[mine], np.zeros(s.numbers)))[0]

    begin = rows, columns = tables._begin(s)
    for _ in range(1000):
        rows = np.array([fitted(columns, a, b) for a, b in zip(known, seen, strict=True)])
        columns = np.array([fitted(rows, a, b) for a, b in zip(known.T, seen.T, strict=True)])

    usual = tables._begin, tables._frames
    try:
        tables._frames = lambda s, steps: iter([passes.append([*steps(known, seen)])])
        for place in (begin, (rows, columns)):
            tables._begin = lambda s, place=place: tuple(part.copy() for part in place)
            next(tables.one_by_one(s))
    finally:
        tables._begin, tables._frames = usual
    first, last = (
        np.sqrt(sum(((a - b) ** 2).sum() for a, b in zip(end[2:4], start[2:4], strict=True)))
        for start, *_, end in passes
    )
    return float(last / first)


# ---- Searches that live on chance


def told_by(outcome, wanted, spread, many):
    """The largest difference in standard errors, for averages over `many` draws."""
    return float((np.abs(outcome - wanted) / (spread / np.sqrt(many) + 1e-12)).max())


def from_mealpy(name):
    """The rule of the app from the same places, many times, whether they are lower or not."""
    rng, many, found = np.random.default_rng(2), 40_000, []
    search = SimpleNamespace(rng=rng, at=HERD[np.argmin(HEIGHTS)], most=1000, tries=SHARE * 1000)
    herd = zoo.Herd.__new__(zoo.Herd)
    herd.search, herd.rng, herd.count, herd.size, herd.memo = search, rng, *HERD.shape, {}
    herd.here, herd.heights, herd.math = HERD, HEIGHTS, []
    herd.go = herd.try_ = found.append
    for _ in range(many):
        zoo.RULES[name][0](herd)
    found = np.array(found)
    wanted = np.array(MEALPY_NUMBERS[name])
    spread = np.stack([found.std(axis=0), (found**2).std(axis=0)])
    # The other program has its own chance: 200,000 draws.
    return told_by(averages(found), wanted, spread * np.sqrt(1 + many / 200_000), many)


for _name, _title in (("jaya", "Jaya"), ("salps", "Salp swarm")):
    check(
        _title,
        "mealpy 3.1.0, 200,000 draws",
        "where 6 of them go, on average, and the average square, 40,000 draws",
        4.5,
        "standard errors; the largest of 24 is above 4.5 once in 6,000 times",
        kind=CHANCE,
        covers=(f"lab zoo {_name}",),
        short="the program mealpy",
        part="where everybody goes",
    )(lambda name=_name: from_mealpy(name))


@check(
    "One place and one child",
    "the chance to land inside a ball, integrated numerically",
    "how often a child is nearer to the middle, 200,000 children",
    4.5,
    "standard errors; the largest of 3 is above 4.5 once in 50,000 times",
    kind=CHANCE,
    covers=("lab offspring single",),
    short="the chance to land lower, integrated numerically",
    part="how often a child is better",
)
def _single():
    many, worst, n = 200_000, 0.0, 4
    for width in (0.1, 0.3, 0.8):
        asked = []

        def ask(places, asked=asked):
            asked.append(places)
            return (places**2).sum(axis=1)

        class Tile:
            """Every call of the loop is one child, so this one hands out many at once."""

            def __init__(self):
                self.rng = np.random.default_rng(7)

            def normal(self, size):
                return self.rng.normal(size=(many, size[1]))

        search = SimpleNamespace(rng=Tile(), ask=ask, anywhere=lambda _count: np.full((1, n), 0.5))
        next(offspring.single(search, SimpleNamespace(width=width)))
        found = ((asked[1] ** 2).sum(axis=1) <= 1).mean()
        # The step along the way to the middle is one bell, the three beside it a squared length.
        along = np.linspace(-8, 8, 200_001)
        room = np.maximum(1 - (1 + width * along) ** 2, 0) / width**2
        # The chance that the squared length of three bells stays below that room.
        inside = np.array([math.erf(math.sqrt(one / 2)) for one in room])
        inside -= np.sqrt(2 * room / np.pi) * np.exp(-room / 2)
        bell = np.exp(-(along**2) / 2) / math.sqrt(2 * math.pi)
        wanted = float((inside * bell).sum() * (along[1] - along[0]))
        worst = max(worst, told_by(found, wanted, math.sqrt(wanted * (1 - wanted)), many))
    return worst


def broods(way, count, ask, **changes):
    """The generations of a method where nobody is stopped at the edge, on a ground of one's own."""
    usual = offspring.held
    search = SimpleNamespace(
        rng=np.random.default_rng(8), ground=SimpleNamespace(size=4), ask=ask, at=np.zeros(4),
        anywhere=lambda many: np.tile([0.5, -0.3, 0.2, 0.9], (many, 1)),
    )  # fmt: skip
    offspring.held = lambda places: places
    try:
        course = way(search, SimpleNamespace(**changes))
        return [next(course) for _ in range(count)]
    finally:
        offspring.held = usual


@check(
    "Steps that are inherited",
    "the published law: the logarithm of a step moves by a bell",
    "how wide the children stand around their parents, 400,000 numbers",
    4.5,
    "standard errors; the largest of 4 is above 4.5 once in 37,000 times",
    kind=CHANCE,
    covers=("lab offspring adapting", "lab offspring programming"),
    short="the published law of the steps",
    part="how the steps change",
)
def _inherited():
    n, many, flat = 4, 100_000, lambda places: np.zeros(len(places))
    worst = 0.0

    def compare(steps, inside, first):
        """The mean square is w^2 e^(2 t t) for a bell of width t, the fourth 3 w^4 e^(8 t t)."""
        nonlocal worst
        for power, wanted in (
            (2, first**2 * math.exp(2 * inside)),
            (4, 3 * first**4 * math.exp(8 * inside)),
        ):
            each = (steps**power).mean(axis=1)
            worst = max(worst, told_by(each.mean(), wanted, each.std(), len(each)))

    one = broods(offspring.adapting, 1, flat, parents=10, each=many // 10, width=0.3)[0]
    compare(one.born - one.group[0], 1 / (2 * n), 0.3)
    # Here a child has the step of its parent, and hands on a new one. All are equally good, so that
    # those who stay are drawn by lot. The children of children show the new steps.
    first, second = broods(offspring.programming, 2, flat, members=many)
    child = (second.group != first.group[0]).any(axis=1)
    compare((second.born - second.group)[child], 1 / (2 * n) + 1 / (2 * math.sqrt(n)), 0.5)
    return worst


@check(
    "Cross-entropy method",
    "the mean and the spread of the best fifth of a bell, as a formula",
    "the next cloud on a slope, 200,000 points",
    0.01,
    "the noise of 40,000 points that stay",
    kind=CHANCE,
    covers=("lab offspring entropy",),
    short="the best fifth of a bell, as a formula",
    part="where the cloud goes",
)
def _entropy():
    # z cuts off the lowest fifth.
    z = 0.8416212335729143
    height = math.exp(-z * z / 2) / math.sqrt(2 * math.pi) / 0.2
    first, second = broods(offspring.entropy, 2, lambda x: x[:, 0], members=200_000, kept=0.3)
    width = float(EDGE)
    middle = np.array([-0.7 * height * width, 0, 0, 0])
    spread = 0.3 * width + 0.7 * width * np.array([math.sqrt(1 + z * height - height**2), 1, 1, 1])
    found = second.born.mean(axis=0), second.born.std(axis=0)
    assert np.allclose(first.born.mean(axis=0), 0, atol=0.03)
    return float(max(np.abs(found[0] - middle).max(), np.abs(found[1] - spread).max()) / width)


@check(
    "JADE",
    "the published formula, over all it can draw",
    "the average place of 12 children, and its square, 60,000 draws",
    4.8,
    "standard errors; the largest of 48 is above 4.8 once in 13,000 times",
    kind=CHANCE,
    covers=("lab offspring jade", "lab offspring shade", "lab offspring lshade"),
    short="the published formula, over all it can draw",
    part="where the children stand",
)
def _jade():
    rng, count, n, many = np.random.default_rng(9), 12, 2, 60_000
    group, old = rng.uniform(-0.4, 0.4, (count, n)), rng.uniform(-0.4, 0.4, (5, n)) + 0.3
    heights, forces, mixes = rng.random(count), rng.uniform(0.3, 1, count), rng.random(count)
    born = np.array([
        offspring._to_the_best(rng, group, heights, old, forces, mixes, 0.25, {})[2]
        for _ in range(many)
    ])  # fmt: skip
    best, pool = group[np.argsort(heights)[:3]], np.concatenate([group, old])
    wanted = np.zeros((2, count, n))
    for i in range(count):
        made = np.array([
            group[i] + forces[i] * (lead - group[i] + group[a] - pool[b])
            for lead in best
            for a in range(count) if a != i
            for b in range(len(pool)) if b not in (i, a)
        ])  # fmt: skip
        # One number is taken over in any case.
        share = 1 / n + (1 - 1 / n) * mixes[i]
        for power in (1, 2):
            wanted[power - 1, i] = (
                share * (made**power).mean(axis=0) + (1 - share) * group[i] ** power
            )
    spread = np.stack([born.std(axis=0), (born**2).std(axis=0)])
    return told_by(averages(born), wanted, spread, many)


@check(
    "New places, anywhere",
    "the share of the ground that is lower, counted on a fine grid",
    "how often 300 tries get below a height, 4,000 runs",
    4.5,
    "standard errors; the largest of 5 is above 4.5 once in 30,000 times",
    kind=CHANCE,
    covers=("lab offspring chance", "lab swarms chance", "lab zoo chance"),
    short="the share of the ground that is lower",
    part="how low it gets",
)
def _anywhere():
    line, tries, runs = (np.arange(2000) + 0.5) / 1000 * EDGE - EDGE, 300, 4000
    at, worst = np.stack(np.meshgrid(line, line), axis=-1), 0.0
    for kind in GROUNDS:
        all_ = Ground(kind).heights(at)
        level = np.quantile(all_, 1 / tries)
        share = float((all_ <= level).mean())
        s = SimpleNamespace(ground=kind, pairs=1, tries=tries, members=30)
        hits = 0
        for seed in range(runs):
            search, course = offspring._made("chance", s, seed)
            next(one for one in course if search.over)
            hits += search.best <= level
        wanted = 1 - (1 - share) ** tries
        worst = max(worst, told_by(hits / runs, wanted, math.sqrt(wanted * (1 - wanted)), runs))
    return worst


@check(
    "A sum of both goals",
    "the lowest place of every sum, as a formula",
    "the sum that each of its searches reaches, as a part of the lowest one",
    0.02,
    "each search has only its share of the tries",
    kind=METHOD,
    covers=("lab front sums",),
    short="the lowest place of every sum, as a formula",
)
def _sums():
    s = settings_of("front", "sums", kind="in", numbers=5, tries=40_000)
    task = front.Task(s, np.random.default_rng(11))
    last = next(one for one in front.sums(task, s) if task.over)
    worst = 0.0
    for a, found in zip(np.linspace(0.05, 0.95, front.MIXES), last.goals, strict=True):
        # a f + (1 - a)(1 - sqrt f) is lowest where f = ((1 - a) / 2a)^2, or at the edge.
        first = min(((1 - a) / (2 * a)) ** 2, 1)
        lowest = a * first + (1 - a) * (1 - math.sqrt(first))
        worst = max(worst, float((found @ [a, 1 - a] - lowest) / lowest))
    return worst
