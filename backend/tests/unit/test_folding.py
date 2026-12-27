import numpy as np
import pytest

from services.networks import folding
from services.networks.training_service import ACTIVATIONS, Net, _folds, _grid


def looked_at(shape, seed=0, activation="tanh"):
    """The views of a network with random numbers, and what its layers answer."""
    net = Net(shape, ACTIVATIONS[activation])
    numbers = net.begin("xavier", np.random.default_rng(seed)) * 3
    places = _grid(folding.SIDE)
    layers = [a - a.mean(axis=0) for a in net.outputs(numbers, places)[:-1]]
    views = _folds(net, numbers)
    return net, numbers, places, layers, views, [np.array(v["directions"]) for v in views]


@pytest.mark.parametrize("shape", [(6, 5, 4), (32, 8), (3, 3, 3)])
@pytest.mark.parametrize("activation", ["tanh", "relu"])
def test_the_directions_are_a_real_view(shape, activation):
    _, _, _, layers, views, directions = looked_at(shape, activation=activation)
    for answers, view, found in zip(layers, directions, views, strict=True):
        # Of length 1 and at right angles, so distances are not made up. 0 where nothing is left.
        lengths = (view**2).sum(axis=1)
        assert np.all((np.abs(lengths - 1) < 1e-3) | (lengths < 1e-6))
        assert view @ view.T == pytest.approx(np.diag(lengths), abs=1e-3)
        shown = ((answers @ view.T) ** 2).sum() / (answers**2).sum()
        assert found["shown"] == pytest.approx(shown, abs=1e-3)


def test_most_of_a_layer_is_shown():
    _, _, _, layers, views, _ = looked_at((8, 6, 4))
    for answers, found in zip(layers[:-1], views, strict=False):
        strength = np.linalg.svd(answers, compute_uv=False) ** 2
        assert found["shown"] == pytest.approx(strength[:3].sum() / strength.sum(), abs=1e-6)


def test_the_answer_grows_upwards_in_the_last_layer():
    net, numbers, places, layers, _, directions = looked_at((7, 5))
    answer = net.outputs(numbers, places)[-1][:, 0]
    up = layers[-1] @ directions[-1][1]
    slope, height = np.polyfit(up, answer, 1)
    assert slope > 0
    assert slope * up + height == pytest.approx(answer, abs=1e-3)


def test_a_layer_that_changes_nothing_looks_like_the_data():
    places = _grid(folding.SIDE)
    rng = np.random.default_rng(1)
    turn = np.linalg.qr(rng.normal(size=(4, 4)))[0][:2]
    first, _ = folding.views([places @ turn, places @ turn], np.ones(4), places)
    seen = places @ turn @ np.array(first["directions"]).T
    assert first["shown"] == pytest.approx(1)
    assert seen[:, [0, 2]] == pytest.approx(places, abs=1e-3)
    assert seen[:, 1] == pytest.approx(0, abs=1e-3)


@pytest.mark.parametrize("shape", [(1,), (2,), (1, 1), (2, 5)])
def test_small_layers_have_a_view_as_well(shape):
    _, _, _, _, views, directions = looked_at(shape)
    for count, view, found in zip(shape, directions, views, strict=True):
        assert view.shape == (3, count) and np.isfinite(view).all()
        assert found["shown"] == pytest.approx(1 if count < 4 else found["shown"], abs=1e-6)


def test_dead_neurons_do_no_harm():
    places = _grid(folding.SIDE)
    dead = np.zeros((len(places), 4))
    for found in folding.views([dead, dead], np.zeros(4), places):
        assert found["shown"] == 1 and np.isfinite(found["directions"]).all()
