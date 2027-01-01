"""The labs that learn, follow and play, against what can be calculated in another way."""

import numpy as np
import pytest
from test_lab_methods import frames, settings

from labs import LABS, bandits, digits, making, memory, patterns, tables, ties, tracking, world
from labs.slopes import Adam, Layers, Value, joined


def measured(calculate, weights, step=1e-6):
    """Slopes by trying: the loss a little to both sides of every number."""
    slopes = []
    for one in weights:
        slope = np.zeros_like(one.data)
        for at in np.ndindex(one.data.shape):
            kept, both = one.data[at], []
            for side in (step, -step):
                one.data[at] = kept + side
                both.append(float(calculate().data))
            one.data[at] = kept
            slope[at] = (both[0] - both[1]) / (2 * step)
        slopes.append(slope)
    return slopes


def right_slopes(calculate, weights):
    calculate().back()
    for one, slope in zip(weights, measured(calculate, weights), strict=True):
        assert one.slope == pytest.approx(slope, abs=1e-6)


def test_every_operation_passes_its_slope_back():
    rng = np.random.default_rng(0)
    a, b, c = (
        Value(rng.normal(size=(3, 4))),
        Value(rng.normal(size=(4, 2))),
        Value(rng.normal(size=2)),
    )

    def calculate():
        z = (a @ b + c).tanh()
        z = z * c - (z**2 + 1) / ((z * 0.3).exp() + 1)
        z = joined([z, z.sigmoid(), z.relu()])
        z = z + (z * z + 1).log() - (2 - z).reshape(6, 3).reshape(3, 6)
        return z.log_chances()[[0, 1, 2, 2], [1, 0, 5, 5]].mean() + z.sum(axis=1).mean()

    right_slopes(calculate, [a, b, c])


@pytest.mark.parametrize("kind", [memory.Plain, memory.Gru, memory.Lstm])
def test_the_slopes_through_time_are_right(kind):
    rng = np.random.default_rng(0)
    net, x = kind(3, rng), rng.normal(size=(2, 6))
    right_slopes(lambda: (net.read(x)[0] ** 2).mean(), net.weights + net.out)


def test_the_slopes_of_a_flow_a_coder_and_a_window_are_right():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, 2))
    flow = making.Flow(3, 4, rng)
    right_slopes(lambda: (flow.to_noise(x)[0] ** 2).sum() - flow.to_noise(x)[1].sum(), flow.weights)
    coder, noise = making.Coder(2, 3, rng), rng.normal(size=(5, 2))
    right_slopes(lambda: sum(coder.loss(x, noise, 0.5)[:2], Value(0)), coder.weights)
    s = settings("digits", "convolution", windows=2, wide=3)
    net, pictures = digits.Convolution(s, rng), rng.random((3, 64))
    right_slopes(lambda: net(pictures).log_chances()[[0, 1, 2], [1, 2, 3]].mean(), net.weights[:2])


def test_adam_makes_its_first_step_as_long_as_the_rate():
    one = Value([3.0, -2.0])
    Adam([one], 0.1).step((one * one).sum())
    assert one.data == pytest.approx([2.9, -1.9])


def test_a_flow_can_be_undone_and_its_chances_add_up_to_one():
    rng = np.random.default_rng(1)
    flow = making.Flow(6, 8, rng)
    for w in flow.weights:
        w.data = w.data + 0.15 * rng.normal(size=w.data.shape)
    x = rng.normal(size=(50, 2))
    assert flow.from_noise(flow.to_noise(x)[0].data) == pytest.approx(x, abs=1e-9)
    line = np.linspace(-12, 12, 481)
    grid = np.stack(np.meshgrid(line, line), axis=-1).reshape(-1, 2)
    assert np.exp(flow.likely(grid)).sum() * (line[1] - line[0]) ** 2 == pytest.approx(1, abs=0.01)


def test_kernel_density_is_that_of_scikit_learn():
    from sklearn.neighbors import KernelDensity

    s, all_frames = frames("making", "kernels")
    x, new = making._data(s)
    for k, wide in enumerate(np.geomspace(s.narrowest, 1, 40)):
        if k % 13 == 0:
            reference = KernelDensity(bandwidth=wide).fit(x).score_samples(new).mean()
            mark = all_frames[k].marks["log-likelihood"]["test points"]
            assert mark == pytest.approx(reference, abs=1e-6)


def test_the_energy_of_a_hopfield_network_only_falls():
    for count in (3, 8):
        for seed in range(5):
            _, all_frames = frames("patterns", "hopfield", count=count, data_seed=seed)
            assert np.all(np.diff([frame.marks["energy"] for frame in all_frames]) <= 1e-12)


def test_the_machine_learns_less_energy_for_its_pictures():
    rng = np.random.default_rng(0)
    machine = patterns.Machine(3, rng)
    machine.ties += rng.normal(size=machine.ties.shape)
    machine.dots += rng.normal(size=64)
    machine.neurons += rng.normal(size=3)
    v = patterns.KNOWN[0]
    # The free energy is what is left when all states of the hidden neurons are added up.
    every = np.array(list(np.ndindex(2, 2, 2)), dtype=float)
    energies = -(v @ machine.dots) - every @ machine.neurons - every @ (v @ machine.ties)
    assert machine.energy(v) == pytest.approx(-np.log(np.exp(-energies).sum()))
    _, all_frames = frames("patterns", "boltzmann")
    gaps = [frame.marks["energy gap to random patterns"] for frame in all_frames]
    assert gaps[-1] > 10 > abs(gaps[0])


def test_the_kalman_filter_is_the_exact_answer():
    """All moments at once as one large Gaussian give the same last guess."""
    s = settings("tracking", "kalman", moments=12, hidden=0.3)
    on, chance, look, blur = tracking.model(s)
    _, seen = tracking.make(s)
    start = np.diag([1, 1, 0.05, 0.05])
    ways = [np.linalg.matrix_power(on, k) for k in range(12)]
    # Every state is the first one carried on, and every push since then carried on.
    whole = np.zeros((48, 48))
    for a in range(12):
        for b in range(12):
            part = ways[a] @ start @ ways[b].T
            for push in range(1, min(a, b) + 1):
                part = part + ways[a - push] @ chance @ ways[b - push].T
            whole[4 * a : 4 * a + 4, 4 * b : 4 * b + 4] = part
    first = np.concatenate([way @ np.append(seen[0], [0, 0]) for way in ways])
    known = np.flatnonzero(~np.isnan(seen).any(axis=1))
    eye = np.zeros((2 * len(known), 48))
    for row, k in enumerate(known):
        eye[2 * row : 2 * row + 2, 4 * k : 4 * k + 4] = look
    spread = eye @ whole @ eye.T + blur[0, 0] * np.eye(2 * len(known))
    answer = first + whole @ eye.T @ np.linalg.solve(spread, seen[known].ravel() - eye @ first)
    *_, last = tracking.kalman(s)
    path = next(one for one in last.layers if one["kind"] == "lines" and one.get("width") == 2.5)
    assert path["paths"][0][-1] == pytest.approx(answer[44:46], abs=2e-4)


def test_the_best_way_is_better_than_any_other():
    """Viterbi against all ways, on few fields and few moments."""
    rng = np.random.default_rng(0)
    fields, line = 3, np.arange(3)
    history, best = [], np.log(rng.random((fields, fields)))
    begin, steps = best.copy(), np.log(rng.random((4, fields, fields, fields, fields)))
    # Steps in both directions are independent, as on the page.
    one = np.log(rng.random((fields, fields)))
    for fit in steps[:, 0, 0]:
        first = best[:, None, :] + one[:, :, None]
        from_x, best = first.argmax(axis=0), first.max(axis=0)
        second = best[:, :, None] + one[None]
        from_y, best = second.argmax(axis=1), second.max(axis=1) + fit
        history.append((from_x, from_y))
    way = tracking._back(best, history, line)
    top = -np.inf
    places = list(np.ndindex(fields, fields))
    scores = {place: begin[place] for place in places}
    for fit in steps[:, 0, 0]:
        scores = {
            (a, b): max(v + one[c, a] + one[d, b] for (c, d), v in scores.items()) + fit[a, b]
            for a, b in places
        }
    top = max(scores.values())
    said = begin[tuple(way[0])]
    for fit, was, now in zip(steps[:, 0, 0], way, way[1:], strict=False):
        said += one[was[0], now[0]] + one[was[1], now[1]] + fit[tuple(now)]
    assert said == pytest.approx(top) == pytest.approx(best.max())


def test_page_rank_is_the_first_vector_of_the_walk():
    s, all_frames = frames("ties", "importance")
    net = ties.Net(s)
    n = len(net.ties)
    walk = s.follow * net.ties / net.ties.sum(axis=1, keepdims=True) + (1 - s.follow) / n
    values, vectors = np.linalg.eig(walk.T)
    rank = np.abs(np.real(vectors[:, np.argmax(np.real(values))]))
    rank /= rank.sum()
    said = float(all_frames[-1].scores[0][0].split()[0])
    assert said == pytest.approx(100 * rank.max(), abs=0.051)


def test_label_spreading_ends_where_the_equation_says():
    s, all_frames = frames("ties", "spreading")
    net = ties.Net(s)
    degree = net.ties.sum(axis=1)
    flow = net.ties / np.sqrt(np.outer(degree, degree))
    known = np.where(net.told[:, None], np.eye(s.circles)[net.circle], 0)
    exact = np.linalg.solve(np.eye(len(flow)) - s.far * flow, known)
    guess = np.array(all_frames[-1].layers[1]["color"])
    assert np.mean(exact.argmax(axis=1) == guess) > 0.98


def test_a_table_without_noise_is_filled_exactly():
    _, all_frames = frames("tables", "alternating", noise=0, price=0, rounds=40)
    assert all_frames[-1].marks["error"]["missing entries (test)"] < 1e-3
    s, unlucky = frames("tables", "alternating", seed=0)
    assert (
        unlucky[-1].marks["error"]["missing entries (test)"]
        > unlucky[0].marks["error"]["missing entries (test)"]
    )
    greedy = frames("tables", "alternating", numbers=8, price=0)[1][-1].marks["error"]
    assert greedy["known entries (training)"] < 0.01 < 0.1 < greedy["missing entries (test)"]
    slow = frames("tables", "one_by_one")[1][-1].marks["error"]
    assert slow["missing entries (test)"] < slow["predicting the mean"] / 2
    assert tables.ROWS * tables.COLUMNS == len(unlucky[0].layers[0]["values"]) and s.tastes == 2


def test_the_worth_of_a_way_is_what_walking_brings():
    """The exact worth against many walks, and the best way against value iteration."""
    s = settings("world", "dyna")
    one, rng = world.World(s), np.random.default_rng(0)
    best, q = one.best()
    policy = world.greedy(q)
    assert one.worth(policy) == pytest.approx(best, abs=1e-9)
    mixed = 0.7 * policy + 0.3 / 4
    total = []
    for _ in range(3000):
        place, done, share, sum_of = world.START, False, 1.0, 0.0
        while not done and share > 1e-3:
            place, gain, done = one.step(place, rng.choice(4, p=mixed[place]), rng)
            sum_of, share = sum_of + share * gain, share * world.LATER
        total.append(sum_of)
    near = 4 * np.std(total) / np.sqrt(len(total))
    assert np.mean(total) == pytest.approx(one.worth(mixed)[world.START], abs=near)


@pytest.mark.parametrize("method", [m for m in LABS["world"].methods if m != "tree_search"])
def test_every_agent_finds_a_good_way(method):
    _, all_frames = frames("world", method)
    mark = all_frames[-1].marks["expected return"]
    assert mark["now"] > 0.5 * mark["optimal"] > 0
    assert mark["now"] <= mark["optimal"] + 1e-9


def test_thinking_ahead_reaches_the_goal():
    # Where nothing slips it once ran into the wall for ever: a thought that came back to a field
    # counted there again and again.
    for slip, least in ((0.1, 4), (0, 3)):
        ends = [
            [*world.tree_search(settings("world", "tree_search", seed=seed, slip=slip))][-1].say
            for seed in range(4)
        ]
        assert ends.count("Goal reached.") >= least


def test_what_the_examples_of_the_bandits_say():
    lost = "regret"
    usual = frames("bandits", "greedy")[1][-1].marks
    never = frames("bandits", "greedy", curious=0)[1][-1].marks
    best = "runs playing the best arm, in %"
    assert never[best] < usual[best]
    thompson = [frame.marks[lost] for frame in frames("bandits", "thompson", rounds=2000)[1]]
    greedy = [frame.marks[lost] for frame in frames("bandits", "greedy", rounds=2000)[1]]
    assert greedy[-1] > 2 * thompson[-1]
    s = settings("bandits", "bounds")
    assert len(bandits._pays(s)) == s.machines


def test_what_the_examples_of_the_memory_say():
    def end(method, **other):
        return frames("memory", method, **other)[1][-1].marks["error"]

    assert end("rnn", gap=20)["test"] > 2 * end("lstm", gap=20)["test"]
    wave = end("gru", task="wave", gap=3)
    assert wave["test"] < 0.2 * wave["always answering 0"]
    far = end("lstm", task="echo", gap=18, steps=400)
    assert far["training"] < 0.5 < far["always answering 0"] <= far["test"] + 1e-9


def test_what_the_examples_of_the_pictures_say():
    def end(method, **other):
        return frames("patterns", method, **other)[1][-1]

    assert end("hopfield").scores[0][0] == "100.0 %"
    assert "spurious state" in end("hopfield", count=8).say
    assert end("modern", count=8, sharp=30).scores[0][0] == "100.0 %"
    assert end("boltzmann").scores[0][0] == "100.0 %"


def test_what_the_examples_of_the_other_labs_say():
    def right(lab, method, **other):
        mark = frames(lab, method, **other)[1][-1].marks["accuracy, in %"]
        return next(iter(mark.values()))

    assert right("ties", "convolution") > 75 and right("ties", "spreading") > 75
    assert right("ties", "convolution", mixed=0.65) < 50
    assert min(right("digits", method) for method in LABS["digits"].methods) > 90
    assert right("digits", "full", push=1) < 60
    assert right("digits", "convolution", rows=30) < 85

    def away(method, **other):
        mark = frames("tracking", method, **other)[1][-1].scores
        return [float(value.replace("−", "-")) for value, _ in mark]

    # The last example fails on purpose: test_failing_examples.py.
    for example in LABS["tracking"].examples[:-1]:
        mine, plain = away(example.method, **example.settings)
        assert mine < plain
    wild = {"wild": 0.2, "believed": 0.15}
    assert away("particles", doubt=0.2, **wild)[0] < away("kalman", **wild)[0]
    good = [f.marks["log-likelihood"]["test points"] for f in frames("making", "kernels")[1]]
    assert 0 < int(np.argmax(good)) < len(good) - 1
    flow = frames("making", "flow")[1]
    assert flow[-1].marks["log-likelihood"]["test points"] > max(good) - 0.3
    coder = [f.marks["loss per point (ELBO)"]["together"] for f in frames("making", "vae")[1]]
    assert coder[-1] < coder[0] / 3


def test_full_layers_have_a_weight_for_every_pair():
    net = Layers((3, 5, 2), np.random.default_rng(0))
    assert [w.data.shape for w in net.weights] == [(3, 5), (5,), (5, 2), (2,)]
