"""The solution every network is compared with, against exact ones that share no code with it.

A wrong reference would blame the network, so it has to keep its promise wherever it answers: at
99 of 100 places it is off by less than a hundredth of the height of the solution. If not, it refuses.
"""

import numpy as np
import pytest

from services.equations import reference
from services.equations.reference import NoReference, Problem, solve
from services.equations.set_up import set_up

PI = np.pi
UNIT = {"x": (0, 1), "z": (0, 1), "t": (0, 1)}


def solved(text, spans=None):
    """The solution of the first unknown, and 4,000 places by chance in its range."""
    made = set_up(text)
    named = [(one["name"], one["low"], one["high"]) for one in made["columns"]]
    named = [(name, *(spans or {}).get(name, (low, high))) for name, low, high in named]
    found = solve([one["text"] for one in made["equations"]], made["unknowns"], named, {})
    chance = np.random.default_rng(0)
    return found[made["unknowns"][0]], {n: chance.uniform(a, b, 4000) for n, a, b in named}


def burgers(friction):
    """Cole and Hopf: u_t + u u_x = f u_xx from −sin(πx) is a quotient of two heat problems.

    The integrals over a Gaussian are taken with 200 places after Gauss and Hermite.
    """
    z, weight = np.polynomial.hermite.hermgauss(200)

    def exact(x, t):
        y = x[:, None] - np.sqrt(4 * friction * np.maximum(t, 1e-12))[:, None] * z
        power = -np.cos(PI * y) / (2 * PI * friction)
        part = weight * np.exp(power - power.max(axis=1, keepdims=True))
        return -(np.sin(PI * y) * part).sum(axis=1) / part.sum(axis=1)

    return exact


def layer(friction):
    """f u'' + u' + u = 0 from 0 to 1: a thin layer at the beginning."""
    root = np.sqrt(1 - 4 * friction)
    a, b = (-1 + root) / (2 * friction), (-1 - root) / (2 * friction)
    return lambda t: (np.exp(a * t) - np.exp(b * t)) / (np.exp(a) - np.exp(b))


def warm_rod(x, t):
    """A rod that is 1 everywhere at first and 0 at its ends: the series of Fourier."""
    k = np.arange(1, 400, 2)[:, None]
    return (4 / PI / k * np.sin(k * PI * x) * np.exp(-((k * PI) ** 2) * t)).sum(axis=0)


STEEP = "u_t + u*u_x = {}*u_xx; u(-1,t) = 0; u(1,t) = 0; u(x,0) = -sin(pi*x)"
WIDE = {"x": (-1, 1), "t": (0, 1)}
KNOWN = {
    "motion to the right": (
        "u_t = -u_x", None, lambda x, t: np.where(x > t, np.sin(PI * (x - t)), 0)),
    "motion to the left": (
        "u_t = u_x", None, lambda x, t: np.where(x + t < 1, np.sin(PI * (x + t)), 0)),
    "Burgers 0.1": (STEEP.format(0.1), WIDE, burgers(0.1)),
    "Burgers 0.03": (STEEP.format(0.03), WIDE, burgers(0.03)),
    "Burgers 0.01": (STEEP.format(0.01), WIDE, burgers(0.01)),
    "motion and friction": (
        "u_t = 0.2u_xx + u_x; u(x,0) = exp(-2.5x)*sin(pi*x)", None,
        lambda x, t: np.exp(-2.5 * x - (0.2 * PI**2 + 1.25) * t) * np.sin(PI * x)),
    "a cold end on a warm rod": ("u_t = u_xx; u(x,0) = 1", None, warm_rod),
    "a fast string": (
        "u_tt = u_xx; u(x,0) = sin(5*pi*x)", None,
        lambda x, t: np.cos(5 * PI * t) * np.sin(5 * PI * x)),
    "a pushed membrane": (
        "u_xx + u_zz = -2*pi^2*sin(pi*x)*sin(pi*z)", None,
        lambda x, z: np.sin(PI * x) * np.sin(PI * z)),
    "a very fast spring": ("u'' + 10000u = 0", None, lambda t: np.cos(100 * t)),
    "a jerk at the beginning": (
        "u' = -50*(u - cos(t)); u(0) = 0", None,
        lambda t: (2500 * (np.cos(t) - np.exp(-50 * t)) + 50 * np.sin(t)) / 2501),
    "a thin layer": ("0.01u'' + u' + u = 0; u(0) = 0; u(1) = 1", {"t": (0, 1)}, layer(0.01)),
}  # fmt: skip


@pytest.mark.parametrize("name", KNOWN)
def test_it_keeps_its_promise(name):
    text, spans, exact = KNOWN[name]
    found, places = solved(text, spans)
    truth = exact(*places.values())
    off = np.quantile(np.abs(found(places) - truth), 0.99)
    assert off < 0.01 * np.ptp(truth)


@pytest.mark.parametrize(
    ("text", "spans", "why"),
    [
        # Given at the edge where everything leaves: there is no solution at all.
        ("u_t = u_x; u(0,t) = 0", None, "changes with the grid"),
        ("u_t = -u_x; u(1,t) = 0", None, "changes with the grid"),
        # A front far thinner than any grid here.
        (STEEP.format(0.003), WIDE, "grid|runs away"),
        # Close to a tone of its own the membrane answers to the last digit of the grid.
        ("u_xx + u_zz + 98.7*u = 0", None, "changes with the grid"),
        # Lorenz: after 40 moments an error of 1e-10 has grown to the size of everything.
        ("x' = 10*(y - x)\ny' = x*(28 - z) - y\nz' = x*y - 8/3*z\nx(0) = 1; y(0) = 1; z(0) = 1",
         {"t": (0, 40)}, "smallest rounding"),
        # Heat that flows back.
        ("u_t = -0.2*u_xx", None, "runs away"),
    ],
)  # fmt: skip
def test_what_it_cannot_follow_is_refused(text, spans, why):
    with pytest.raises(NoReference, match=why):
        solved(text, spans)


def errors(text, way, grids, exact):
    """The largest error at the places of each grid."""
    made = set_up(text)
    names = [one["name"] for one in made["columns"]]
    told = [
        reference.understood(reference.spelled(one["text"], ["u"], names), ["u"])
        for one in made["equations"]
    ]
    problem = Problem(told, ["u"], [(name, *UNIT[name]) for name in names], {})
    found = []
    for grid in grids:
        table = getattr(problem, way)(grid)["u"]
        places = np.meshgrid(*table.axes.values(), indexing="ij")
        found.append(np.abs(table.values - exact(*places)).max())
    return np.array(found)


STRIPS, SHEETS = reference.STRIPS, reference.SHEETS


@pytest.mark.parametrize(
    ("text", "way", "grids", "exact", "leading"),
    [
        # The three-point curvature of sin(πx) is too small by the part (πh)²/12. In the heat
        # equation that changes exp(−νπ²t), at most by π²h²/(12e).
        ("u_t = 0.2u_xx", "_in_time", STRIPS,
         lambda x, t: np.exp(-0.2 * PI**2 * t) * np.sin(PI * x), PI**2 / 12 / np.e),
        # In the wave equation the frequency π is too small by the part (πh)²/24: at t = 1/2,
        # where the string moves fastest, and later where t·|sin(πt)| is largest, 1.82/π.
        ("u_tt = u_xx", "_in_time", STRIPS,
         lambda x, t: np.cos(PI * t) * np.sin(PI * x), PI**2 / 24 * 1.8197),
        # The membrane is off by the same part (πh)²/12 as its curvature.
        ("u_xx + u_zz = -2*pi^2*sin(pi*x)*sin(pi*z)", "_sheet", SHEETS,
         lambda x, z: np.sin(PI * x) * np.sin(PI * z), PI**2 / 12),
    ],
)  # fmt: skip
@pytest.mark.filterwarnings("ignore::FutureWarning")  # scipy.sparse on whole numbers
def test_the_error_shrinks_as_the_theory_says(text, way, grids, exact, leading):
    found = errors(text, way, grids, exact)
    steps = np.array([1 / ((g[0] if isinstance(g, tuple) else g) - 1) for g in grids])
    # The integrator over the time adds a little of its own, about ten times its tolerance of 1e-6.
    assert found == pytest.approx(leading * steps**2, rel=0.01, abs=1e-5)
    assert np.log2(found[0] / found[1]) == pytest.approx(2, abs=0.15)
