"""Two networks learn how something moves. One of them learns an energy, and so it cannot lose any."""

from functools import lru_cache

import numpy as np

from core.told import equation, line
from labs.lab import Choice, Dial, Example, Frame, Lab, Method, cells, dots, lines, percent, words
from services.physics.loss import Equations, Loss, Term, alike
from services.physics.network import Network, Scales
from services.physics.training import train

STRIDE, FRAMES, GRID = 0.05, 100, 30
SMALL = 3e-3  # a penalty on large weights, so that no network makes a bend out of the noise
CLOSE = 0.15  # so much of its energy may be off before it counts as won or lost

# The height of the ground, its slope, how far place and speed go, and where the ground ends.
LANDS = {
    "pendulum": (lambda q: 4 * (1 - np.cos(q)), lambda q: 4 * np.sin(q), 2.6, 4.0),
    "spring": (lambda q: 2 * q**2, lambda q: 4 * q, 2.0, 4.2),
    "wells": (lambda q: q**4 / 2 - q**2 + 0.5, lambda q: 2 * q**3 - 2 * q, 1.7, 2.1),
}


class Land:
    def __init__(self, name, friction):
        self.height, self.slope, self.far, self.fast = LANDS[name]
        self.friction = friction
        self.most = float(self.height(self.far))  # the energy up to which something was measured

    def energy(self, q, p):
        return p**2 / 2 + self.height(q)

    def moves(self, state):
        q, p = state
        return np.stack([p, -self.slope(q) - self.friction * p])


class Learned:
    """A network after its training, and how well it knows the slopes at places it has not seen."""

    def __init__(self, keeps, land, noise, rows, neurons, steps, seed):
        self.keeps, self.land = keeps, land
        rng = np.random.default_rng(seed)
        q, p = self._places(rng, rows)
        right = land.moves((q, p))
        size = right.std()
        a, b = right + noise * size * rng.normal(size=right.shape)
        # How a place and a speed change follows from the slopes of the energy (Hamilton).
        unknowns = ("h",) if keeps else ("f", "g")
        texts = ("diff(h, p) = a", "diff(h, q) = 0 - b") if keeps else ("f = a", "g = b")
        spans = [("q", -land.far, land.far), ("p", -land.fast, land.fast)]
        equations = Equations(unknowns, spans, {}, {}, measured=("a", "b"))
        reads = [equations.read(Term(text, text, 1, 0)) for text in texts]
        self.network = Network(2, neurons, 1, len(unknowns))
        sizes = np.full((1, 1, len(unknowns)), size * (land.fast / 2 if keeps else 1))
        ends = np.array([land.far, land.fast])
        self.scales = Scales(-ends, ends, np.zeros_like(sizes), sizes)
        table = [alike({"q": q, "p": p, "a": a, "b": b})] * 2
        loss = Loss(
            equations, self.network, self.scales, reads, table, np.ones((1, 2)), np.full(1, SMALL)
        )
        self.theta = train(loss, loss.start([seed]), steps, "Gauss-Newton").theta
        self.seen = q, p
        fresh = self._places(np.random.default_rng(1000 + seed), 500)
        right = land.moves(fresh)
        self.off = float(np.sqrt(((self.moves(np.array(fresh)) - right) ** 2).mean()) / size)

    def _places(self, rng, count):
        """Places and speeds by chance, as far as the energy of the outermost place goes."""
        found = np.zeros((2, 0))
        ends = np.array([[self.land.far], [self.land.fast]])
        while found.shape[1] < count:
            some = ends * rng.uniform(-1, 1, (2, 200))
            found = np.hstack([found, some[:, self.land.energy(*some) <= self.land.most]])
        return found[:, :count]

    def _ask(self, state, orders):
        flat = np.reshape(state, (2, -1)).T
        return self.network.forward(self.theta, flat[None], frozenset(orders), self.scales)[0]

    def moves(self, state):
        shape = np.shape(state)
        if not self.keeps:
            return self._ask(state, [(0, 0)])[(0, 0)][0].T.reshape(shape)
        found = self._ask(state, [(1, 0), (0, 1)])
        return np.stack([found[(0, 1)][0, :, 0], -found[(1, 0)][0, :, 0]]).reshape(shape)

    def own_energy(self, state):
        return self._ask(state, [(0, 0)])[(0, 0)][0, :, 0]


@lru_cache(maxsize=32)
def _learned(keeps, name, friction, *settings) -> Learned:
    return Learned(keeps, Land(name, friction), *settings)


def walk(moves, state, count, stages=None):
    """Runge–Kutta of the fourth order, with steps so short that it wins and loses nothing itself.

    `stages` is a list that gets the four slopes of every step, for the equations."""
    state, found = np.array(state, float), []
    with np.errstate(all="ignore"):
        for _ in range(count + 1):
            found.append(state)
            a = moves(state)
            b = moves(state + STRIDE / 2 * a)
            c = moves(state + STRIDE / 2 * b)
            d = moves(state + STRIDE * c)
            state = state + STRIDE / 6 * (a + 2 * b + 2 * c + d)
            if stages is not None:
                stages.append((a, b, c, d))
    return np.array(found)


def _frames(s, keeps):
    one = _learned(keeps, s.land, s.friction, s.noise, s.rows, s.neurons, s.steps, s.seed)
    land, count = one.land, round(s.long / STRIDE)
    begin = [s.start * land.far, 0]
    stages = []
    truth, found = walk(land.moves, begin, count), walk(one.moves, begin, count, stages)
    with np.errstate(all="ignore"):
        inside = (np.abs(found) < 1.15 * np.array([land.far, land.fast])).all(axis=1)
    left = count + 1 if inside.all() else int(inside.argmin())
    right_energy, energy = land.energy(*truth.T), land.energy(*found[:left].T)
    whole = right_energy[0]
    sheet = Sheet(land, one, truth)
    own = one.own_energy(found[:left].T) if keeps else None
    shown = np.unique(np.linspace(0, count, FRAMES).round().astype(int))
    for step, k in enumerate(shown):
        gone, now = k >= left, min(k, left - 1)
        change = (energy[now] - right_energy[now]) / whole
        apart = float(np.hypot(*((found[now] - truth[k]) / [land.far, land.fast])))
        facts = {
            "Time": f"{k * STRIDE:.0f}",
            "Training points": str(s.rows),
            "Weights of the network": str(one.network.count),
        }
        if keeps:
            facts["Change of its own energy"] = percent(float(np.abs(own[now] - own[0])) / whole)
        yield Frame(
            step,
            _say(keeps, gone, change, s.friction),
            sheet.layers(truth, found[:left], k, now),
            [
                ("gone" if gone else f"{100 * change:+.0f} %".replace("+0 ", "0 ").replace("-0 ", "0 ").replace("-", "−"), "energy error, relative to the start"),
                (percent(one.off), "error of the derivatives on unseen points"),
            ],
            {
                "energy": {"network": None if gone else energy[now], "true": right_energy[k]},
                "position error": None if gone else apart,
            },
            facts,
            sheet.box,
            _told(keeps, land, found, stages, now, energy, own),
        )  # fmt: skip


def _told(keeps, land, found, stages, now, energy, own):
    """The last step of the way: the slopes the network gives, the step along them, and the energy."""
    q, p = found[now]
    math = []
    if now:
        a, b, c, d = stages[now - 1]
        old = found[now - 1]
        slopes = (
            [line("q_dot = dH/dp", a[0]), line("p_dot = -dH/dq", a[1])]
            if keeps
            else [line("q_dot = f(q, p)", a[0]), line("p_dot = g(q, p)", a[1])]
        )
        math = [
            equation(
                "Hamilton's equations, H from the network"
                if keeps
                else "Derivatives from the network",
                slopes,
            ),
            equation(
                "Runge–Kutta step (RK4)",
                *(
                    row
                    for name, k, slope in (("q", 0, "k"), ("p", 1, "l"))
                    for mean in [(a[k] + 2 * b[k] + 2 * c[k] + d[k]) / 6]
                    for row in (
                        line(
                            f"{slope} = ({slope}_1 + 2*{slope}_2 + 2*{slope}_3 + {slope}_4)/6",
                            mean,
                            **{f"{slope}_{i + 1}": one[k] for i, one in enumerate((a, b, c, d))},
                        ),
                        line(
                            f"{name} = {name}_old + h*{slope}",
                            found[now][k],
                            **{f"{name}_old": old[k], "h": STRIDE, slope: mean},
                        ),
                    )
                ),
            ),
        ]
    if keeps:
        math.append(
            equation("Learned energy", line("H(q, p)", own[now]), line("H at the start", own[0]))
        )
    math.append(
        equation(
            "True energy at this point",
            line("p^2/2", p**2 / 2, p=p),
            line("V(q)", land.height(q)),
            total=("E", energy[now]),
        )
    )
    return math


def _say(keeps, gone, change, friction):
    if gone:
        return "It has left the region of the training data. Predictions there are meaningless."
    if keeps and friction and change > CLOSE:
        return "Friction removes energy, but this network conserves it by construction. The built-in assumption is wrong here."
    if keeps:
        return "It has learned one energy function and moves along a contour of it, so the orbit stays closed."
    if abs(change) < CLOSE:
        return "Every derivative has a small error. So far the errors have not accumulated."
    return f"It {'gains' if change > 0 else 'loses'} a little energy in every cycle. Nothing in the model prevents that."


class Sheet:
    """On the left place against speed, on the right the ground with the ball and its energy."""

    def __init__(self, land, one, truth):
        self.land = land
        self.aside = 2.3 * land.far  # how far the ground lies to the right
        across, up = 1.15 * land.far, 1.15 * land.fast
        self.box = (-across, -up * 1.12, self.aside + across, up * 1.02)
        q = np.linspace(-land.far, land.far, GRID)
        p = np.linspace(land.fast, -land.fast, GRID)
        state = np.stack(np.meshgrid(q, p))
        lead = np.stack([land.slope(state[0]), state[1]])
        # What the network wins at every place, against what is right, in a time of 1.
        wins = (lead * (one.moves(state) - land.moves(state))).sum(axis=0) / land.most
        wins[land.energy(*state) > land.most] = 0
        half = land.far / (GRID - 1), land.fast / (GRID - 1)
        corners = (
            -land.far - half[0],
            -land.fast - half[1],
            land.far + half[0],
            land.fast + half[1],
        )
        ground = np.linspace(-1.08 * land.far, 1.08 * land.far, 90)
        self.below = [
            cells(2.5 * wins, corners, smooth=True, alpha=0.75),
            lines([truth[:1200]], "ink", width=4, alpha=0.22),
            dots(np.array(one.seen).T, "soft", size=0.35, alpha=0.5),
            lines([np.column_stack([self.aside + ground, self.up(land.height(ground))])], "soft", width=2.4),
            words(
                [(0, -up * 1.04), (self.aside, -up * 1.04)],
                ["phase space", "potential and energy"],
                color="soft",
                size=12,
            ),
        ]  # fmt: skip

    def up(self, energy):
        """Where a height of the ground lies in the picture."""
        land = self.land
        return -0.92 * land.fast + 1.75 * land.fast * np.minimum(energy / land.most, 1.12)

    def layers(self, truth, found, k, now):
        path, across = found[: now + 1], self.land.far * 1.08
        layers = [
            *self.below,
            lines(
                [path[::2] if len(path) > 2 else np.vstack([path, path])], 0, width=1.2, alpha=0.6
            ),
        ]
        layers.append(lines([path[-50:] if len(path) > 1 else np.vstack([path, path])], 0, width=3))
        for state, color, dash in ((truth[k], "ink", True), (found[now], 0, False)):
            level = self.up(self.land.energy(*state))
            layers.append(
                lines(
                    [[(self.aside - across, level), (self.aside + across, level)]],
                    color,
                    dash=dash,
                    width=1.8,
                    alpha=0.8,
                )
            )
            place = np.clip(state[0], -across, across)
            layers.append(
                dots([(self.aside + place, self.up(self.land.height(place)))], color, size=2)
            )
            layers.append(dots([state], color, size=1.7))
        return layers


def ordinary(s):
    yield from _frames(s, False)


def keeper(s):
    yield from _frames(s, True)


ENERGY = Lab(
    "Hamiltonian neural network",
    "Two networks learn the motion of a pendulum from the same noisy derivatives and are then integrated from the same start. Gray: true motion. Blue: network. The colours show where it gains (blue) or loses (orange) energy. On the right, the ball in its potential with the energy as a line.",
    {
        "ordinary": Method(
            "Plain network",
            "Input: position and velocity. Output: their two derivatives, with no constraint between them.",
            ordinary,
        ),
        "keeper": Method(
            "Hamiltonian network",
            "Input: position and velocity. Output: one number, the energy H. The derivatives follow from Hamilton’s equations, so H is constant along every trajectory, whatever was learned.",
            keeper,
        ),
    },
    (
        Choice("land", "System", {
            "pendulum": "Pendulum",
            "spring": "Spring",
            "wells": "Double-well potential",
        }),
        Dial("start", "Starting amplitude, relative", 0.7, 0.2, 0.95),
        Dial("long", "Integration time", 60, 10, 120),
        Dial("friction", "Friction", 0, 0, 0.3),
        Dial("noise", "Noise of the derivatives", 0.05, 0, 0.3, most=5),
        Dial("rows", "Training points", 100, 30, 300, whole=True),
        Dial("neurons", "Neurons", 16, 6, 32, whole=True),
        Dial("steps", "Training steps", 60, 10, 150, whole=True),
        Dial("seed", "Seed", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "Energy drift of a plain network",
            "A plain network trained on 100 points. Its derivatives are only 3 % off, but it gains or loses a little energy in every swing. Change the seed: with some the amplitude grows, with others it decays.",
            "ordinary",
        ),
        Example(
            "The same data, Hamiltonian",
            "The derivatives are hardly more accurate. But this network predicts a single energy and moves along its contours. Over 20 seeds its energy error never exceeded 3 %. The median for the plain network was 34 %.",
            "keeper",
        ),
        Example(
            "Double-well potential",
            "The particle has just enough energy to cross the barrier. A network that loses a little stays in one well for good. One that gains energy leaves the region of the training data.",
            "ordinary",
            {"land": "wells", "start": 0.95, "seed": 1},
        ),
        Example(
            "With friction",
            "With friction the true pendulum comes to rest. The Hamiltonian network cannot lose energy, whatever the data says, and keeps swinging. The plain network does better here. A built-in constraint only helps when it is true.",
            "keeper",
            {"friction": 0.05},
        ),
    ),
    equal=False,
    rules=False,
)  # fmt: skip
