"""Walkers that do not look for the highest place, but come to every place as often as it is high."""

from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from labs.lab import (
    Choice,
    Dial,
    Example,
    Frame,
    Lab,
    Method,
    band,
    cells,
    curve,
    dots,
    lines,
    number,
    percent,
    shown,
    words,
)

BOX = (-3, -4.1, 3, 2.5)
LOW, HIGH = np.array([-3.0, -2.4]), np.array([3.0, 2.4])
FAR = 60.0  # who is further away than this has run away for good
FOOT, TALL = -3.75, 1.1  # the strip with the picture from the side
BINS = np.linspace(-3, 3, 31)
MIDDLES = (BINS[1:] + BINS[:-1]) / 2
HOT = np.array([1.0, 2.5, 6.0, 16.0])  # the temperatures of the walkers that change places


class Ridge:
    """A long and narrow hill, as two numbers that go closely together."""

    start, bend = (-1.6, -1.6), np.linalg.inv(0.8 * np.array([[1, 0.95], [0.95, 1]]))

    def height(self, x):
        return -0.5 * ((x @ self.bend) * x).sum(axis=-1)

    def slope(self, x):
        return -x @ self.bend


class Banana:
    """A bent hill: it is easy to go along it and easy to fall off."""

    start, wide, flat, thin = (0.0, -0.8), 0.64, 1.2, 0.09

    def _off(self, x):
        return x[..., 1] - self.flat * x[..., 0] ** 2 + self.flat * self.wide

    def height(self, x):
        return -0.5 * x[..., 0] ** 2 / self.wide - 0.5 * self._off(x) ** 2 / self.thin

    def slope(self, x):
        pull = self._off(x) / self.thin
        return np.stack([-x[..., 0] / self.wide + 2 * self.flat * x[..., 0] * pull, -pull], -1)


class Two:
    """Two hills with nothing between them. The right one holds 70 percent."""

    start, at, wide = (-1.2, -0.6), np.array([[-1.2, -0.6], [1.2, 0.6]]), 0.3
    share = np.array([0.3, 0.7])

    def _each(self, x):
        away = ((x[..., None, :] - self.at) ** 2).sum(axis=-1)
        return np.log(self.share) - away / (2 * self.wide**2)

    def height(self, x):
        each = self._each(x)
        return np.logaddexp(each[..., 0], each[..., 1])

    def slope(self, x):
        each = self._each(x)
        part = np.exp(each - np.logaddexp(each[..., 0], each[..., 1])[..., None])
        return ((self.at - x[..., None, :]) * part[..., None]).sum(axis=-2) / self.wide**2


HILLS = {"ridge": Ridge(), "banana": Banana(), "two": Two()}


@lru_cache(maxsize=4)
def right(name):
    """How often each strip of the picture ought to be visited, added up on a fine and wide net."""
    x, y = np.linspace(-8, 8, 1601), np.linspace(-8, 24, 1601)
    high = np.exp(HILLS[name].height(np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1)))
    along = high.sum(axis=1)
    along /= along.sum()
    # Half of each narrow slice lies left of its middle.
    return np.diff(np.interp(BINS, x, np.cumsum(along) - along / 2)), float(along @ x)


def _near(x):
    return np.clip(x, -FAR, FAR)


# Every way gives all walkers after each move, and which of them have really moved.


def downhill(hill, x, s, rng):
    while True:
        x = _near(x + s.size**2 / 2 * hill.slope(x))
        yield x, np.ones(len(x), bool)


def langevin(hill, x, s, rng):
    """The same step along the slope, and a push by chance that fits its length."""
    while True:
        x = _near(x + s.size**2 / 2 * hill.slope(x) + s.size * rng.normal(size=x.shape))
        yield x, np.ones(len(x), bool)


def _taken(rng, gain):
    return np.log(rng.random(gain.shape)) < gain


def metropolis(hill, x, s, rng):
    while True:
        there = _near(x + s.size * rng.normal(size=x.shape))
        yes = _taken(rng, hill.height(there) - hill.height(x))
        x = np.where(yes[:, None], there, x)
        yield x, yes


def corrected(hill, x, s, rng):
    """Langevin, and then the question of Metropolis. The way back is not as likely as the way there."""
    half = s.size**2 / 2
    while True:
        aim = x + half * hill.slope(x)
        there = _near(aim + s.size * rng.normal(size=x.shape))
        back = there + half * hill.slope(there)
        ways = ((there - aim) ** 2 - (x - back) ** 2).sum(axis=1) / (2 * s.size**2)
        yes = _taken(rng, hill.height(there) - hill.height(x) + ways)
        x = np.where(yes[:, None], there, x)
        yield x, yes


def rolling(hill, x, s, rng):
    """Hamiltonian Monte Carlo: a push, then a ride without friction, then the question."""
    while True:
        push = rng.normal(size=x.shape)
        there, speed = x, push + s.size / 2 * hill.slope(x)
        for k in range(s.ride):
            there = _near(there + s.size * speed)
            speed = _near(speed + s.size * (0.5 if k == s.ride - 1 else 1) * hill.slope(there))
        gain = hill.height(there) - hill.height(x) + ((push**2 - speed**2) / 2).sum(axis=1)
        yes = _taken(rng, gain)
        x = np.where(yes[:, None], there, x)
        yield x, yes


NET = np.linspace(-4, 7, 441)


def one_by_one(hill, x, s, rng):
    """Gibbs: along one direction the hill is only a curve, and from that one can draw directly."""
    k = 0
    while True:
        way, other = k % 2, x[:, 1 - k % 2]
        places = np.empty((len(x), len(NET), 2))
        places[:, :, way], places[:, :, 1 - way] = NET, other[:, None]
        high = hill.height(places)
        sums = np.cumsum(np.exp(high - high.max(axis=1, keepdims=True)), axis=1)
        drawn = rng.random(len(x)) * sums[:, -1]
        at = np.minimum((sums < drawn[:, None]).sum(axis=1), len(NET) - 1)
        x = x.copy()
        x[:, way] = NET[at] + (NET[1] - NET[0]) * (rng.random(len(x)) - 0.5)
        k += 1
        yield x, np.ones(len(x), bool)


def swapping(hill, x, s, rng):
    """Parallel tempering: for hotter walkers the hills are flatter, and neighbours change places."""
    all_x, cold = np.repeat(x[None], len(HOT), axis=0), 1 / HOT[:, None]
    k = 0
    while True:
        there = _near(all_x + s.size * np.sqrt(HOT)[:, None, None] * rng.normal(size=all_x.shape))
        yes = _taken(rng, cold * (hill.height(there) - hill.height(all_x)))
        all_x = np.where(yes[..., None], there, all_x)
        a, b = k % (len(HOT) - 1), k % (len(HOT) - 1) + 1
        high = hill.height(all_x)
        swap = _taken(rng, (cold[a] - cold[b]) * (high[b] - high[a]))[:, None]
        all_x[a], all_x[b] = np.where(swap, all_x[b], all_x[a]), np.where(swap, all_x[a], all_x[b])
        k += 1
        yield all_x[0].copy(), yes[0] | (swap[:, 0] & (a == 0))


WAYS = {
    "metropolis": metropolis,
    "langevin": langevin,
    "corrected": corrected,
    "rolling": rolling,
    "gibbs": one_by_one,
    "swapping": swapping,
    "downhill": downhill,
}


def looks(way, s):
    """How often one move asks for the height or the slope."""
    return s.ride if way == "rolling" else len(HOT) if way == "swapping" else 1


def walked(way, s):
    """Where every walker is after each move, and whether it has moved. The first place is the start."""
    hill, rng = HILLS[s.hill], np.random.default_rng([s.seed, 31])
    if s.begin == "spread":
        x = rng.uniform(LOW, HIGH, (s.walkers, 2))
    else:
        x = np.array(hill.start) + 0.05 * rng.normal(size=(s.walkers, 2))
    moves = max(s.looks // looks(way, s), 2)
    places, moved = np.empty((moves + 1, s.walkers, 2)), np.zeros((moves + 1, s.walkers), bool)
    places[0] = x
    every = WAYS[way](hill, x, s, rng)
    for k in range(1, moves + 1):
        places[k], moved[k] = next(every)
    return places, moved


def worth(line):
    """How many independent draws tell as much about the middle as these ones, for each walker."""
    away = line - line.mean()
    size, count, total = (away**2).mean(), len(line), 1.0
    if size == 0:
        return 1.0
    for k in range(1, count // 2):
        alike = (away[k:] * away[:-k]).mean() / size
        if alike < 0.05:
            break
        total += 2 * alike
    return count / total


def off(name, x):
    """Which share of the visits is at the wrong place, seen from the side."""
    found = np.histogram(x, BINS)[0] / max(x.size, 1)
    wanted = right(name)[0]
    # What lies outside the picture counts as well.
    return 0.5 * (np.abs(found - wanted).sum() + abs(found.sum() - wanted.sum()))


@lru_cache(maxsize=4)
def _ground(name):
    x, y = np.linspace(LOW[0], HIGH[0], 121), np.linspace(HIGH[1], LOW[1], 97)
    high = np.exp(HILLS[name].height(np.stack(np.meshgrid(x, y), axis=-1)))
    wanted = right(name)[0]
    tall = _strip(wanted, name)
    marks = [cells(np.sqrt(high / high.max()), [*LOW, *HIGH], smooth=True, alpha=0.55, relief=1)]
    return [
        *marks,
        lines([[(-3, FOOT), (3, FOOT)]], "soft", width=1, alpha=0.5),
        band(MIDDLES, np.full(30, FOOT), tall, 0),
        curve(MIDDLES, tall, 0, width=2.2),
        words([(0, FOOT - 0.2)], ["marginal density"], color="soft", size=12),
    ]  # fmt: skip


def _strip(share, name):
    return FOOT + TALL * np.minimum(share / (1.25 * right(name)[0].max()), 1.0)


def _frames(way):
    def run(s):
        s = SimpleNamespace(**vars(s))
        places, moved = walked(way, s)
        moves = len(places) - 1
        wanted, middle = right(s.hill)
        first = max(moves // 10, 1)  # on the way from the start they do not count
        rng = np.random.default_rng(0)
        ground = _ground(s.hill)
        for k in sorted(shown(moves, 70)):
            now = places[k]
            seen = places[min(first, k) : k + 1].reshape(-1, 2)
            wrong = off(s.hill, seen[:, 0])
            inside = ((seen >= LOW) & (seen <= HIGH)).all(axis=1)
            some = seen[inside]
            some = some if len(some) <= 700 else some[rng.choice(len(some), 700, replace=False)]
            here = ((now >= LOW) & (now <= HIGH)).all(axis=1)
            way_of_one = places[max(0, k - 25) : k + 1, 0]
            good = ((way_of_one >= LOW) & (way_of_one <= HIGH)).all(axis=1)
            found = np.histogram(seen[:, 0], BINS)[0] / len(seen)
            layers = [*ground, dots(some, "ink", size=0.45, alpha=0.35)]
            layers.append(lines([way_of_one] if good.all() and k else [], 1, width=1.6, alpha=0.9))
            layers += [
                dots(now[here], 1, size=1.1),
                curve(MIDDLES, _strip(found, s.hill), "ink", width=2),
            ]
            lost = int((~here).sum())
            share = float(moved[1 : k + 1].mean()) if k else 1.0
            facts = {
                "Evaluations of the density or its gradient": f"{k * looks(way, s)} per walker",
                "Mean of x": f"{number(float(np.clip(seen[:, 0], -99, 99).mean()))}, exact {number(middle)}",
            }
            if s.hill == "two":
                facts["In the right mode"] = (
                    f"{percent(float((seen[:, 0] > 0).mean()))}, exact 70 %"
                )
            if k > 3 * first and np.ptp(places[first : k + 1, :, 0]) > 0:
                each = worth(places[first : k + 1, :, 0]) * s.walkers
                facts["Effective sample size"] = f"about {each:.0f}"
            yield Frame(
                k,
                _say(way, k, k == moves, wrong, lost, s),
                layers,
                [
                    (percent(wrong), "of the samples are misplaced (total variation)"),
                    (percent(share), "acceptance rate"),
                ],
                {"misplaced samples, in %": 100 * wrong if k else None},
                facts,
                BOX,
            )  # fmt: skip

    return run


def _say(way, k, over, wrong, lost, s):
    if k == 0:
        return (
            "All chains start at the same point."
            if s.begin == "together"
            else "The chains start at random points."
        )
    if lost > s.walkers / 5:
        return "The step size is too large. Many chains diverge."
    if way == "downhill":
        return (
            "Without noise all chains end at the maximum and stay there. This is optimization, not sampling."
            if over
            else "Every chain moves uphill to the nearest maximum."
        )
    if not over:
        return "Orange: current positions. Small dots: all previous samples."
    if wrong < 0.08:
        return "The samples match the target distribution."
    if s.hill == "two" and wrong > 0.2:
        return "The chains hardly ever cross the low-density region between the modes, and no diagnostic from a single chain shows it."
    if way == "langevin":
        return "Close, but biased: without an accept/reject step, a larger step size makes the distribution too wide."
    return "Not converged yet. More steps or another step size would help."  # fmt: skip


def _size(value, high=1.5):
    return Dial("size", "Step size", value, 0.02, high, fine=True)


SAMPLING = Lab(
    "MCMC sampling",
    "The colour shows a probability density. The goal is not its maximum but samples from the whole distribution: a region should be visited in proportion to its probability. Below, the marginal of the samples against the exact one (blue).",
    {
        "metropolis": Method(
            "Metropolis",
            "Proposes a random step. Uphill steps are always accepted, downhill steps with a probability equal to the ratio of the densities.",
            _frames("metropolis"),
            (_size(0.6, 3),),
        ),
        "langevin": Method(
            "Langevin (unadjusted)",
            "Gradient ascent on the log-density plus Gaussian noise. Diffusion models generate samples in the same way.",
            _frames("langevin"),
            (_size(0.15),),
        ),
        "corrected": Method(
            "Langevin with Metropolis correction (MALA)",
            "The same proposal, followed by an accept/reject step. This removes the discretization error.",
            _frames("corrected"),
            (_size(0.3),),
        ),
        "rolling": Method(
            "Hamiltonian Monte Carlo (HMC)",
            "Every chain gets a random momentum and follows Hamiltonian dynamics for several steps. The proposals are far away and still have a high acceptance rate.",
            _frames("rolling"),
            (_size(0.15), Dial("ride", "Leapfrog steps per proposal", 10, 1, 40, whole=True)),
        ),
        "gibbs": Method(
            "Gibbs sampling",
            "Samples one coordinate at a time from its exact conditional distribution, alternating between x and y.",
            _frames("gibbs"),
        ),
        "swapping": Method(
            "Parallel tempering",
            "Four chains at different temperatures. Hot chains see a flattened density and move freely between modes, and neighbouring chains swap their states.",
            _frames("swapping"),
            (_size(0.6),),
        ),
        "downhill": Method(
            "Gradient ascent (no sampling)",
            "For comparison: the Langevin update without the noise.",
            _frames("downhill"),
            (_size(0.25),),
        ),
    },
    (
        Choice("hill", "Target density", {"banana": "Curved (banana)", "ridge": "Long and narrow", "two": "Two separate modes"}),
        Choice("begin", "Initial points", {"together": "All at one point", "spread": "Random"}),
        Dial("walkers", "Chains", 30, 1, 200, whole=True),
        Dial("looks", "Evaluations per chain", 600, 40, 2000, whole=True),
        Dial("seed", "Seed", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "Metropolis sampling",
            "Thirty chains with random proposals. After 600 evaluations the samples match the density to a few percent. The normalization constant was never needed.",
            "metropolis",
        ),
        Example(
            "Without noise",
            "The Langevin update without noise is gradient ascent. All chains end at the maximum. That gives a point estimate and no information about uncertainty.",
            "downhill",
        ),
        Example(
            "HMC on a narrow ridge",
            "On a long ridge most random proposals leave the high-density region. HMC follows the ridge and moves far. For the same number of evaluations its effective sample size is about five times larger.",
            "rolling",
            {"hill": "ridge", "size": 0.25},
        ),
        Example(
            "A missed mode",
            "The other mode holds 70 percent of the probability, and these chains never find it. Their effective sample size still looks good, about 6000. Start the chains at random points and compare.",
            "corrected",
            {"hill": "two"},
        ),
        Example(
            "Parallel tempering",
            "For the hot chains there is hardly a barrier between the modes. They cross it and swap states with the cold chain, which is the one that jumps.",
            "swapping",
            {"hill": "two"},
        ),
        Example(
            "Step size too large",
            "Without an accept/reject step the chains diverge on the steep sides. MALA uses the same proposals, rejects the bad ones, and stays stable.",
            "langevin",
            {"size": 0.3},
        ),
    ),
    rules=False,
)  # fmt: skip
