"""The small network: a plane through three trained results in a space of 19 numbers."""

import numpy as np
import pytest

from models import MODELS
from models.network import _cost, _plane, _predict, _slope
from services import DataService

NETWORK = MODELS.get("network")
NUMBERS = NETWORK.numbers
KIND = (NETWORK.activation, NETWORK.penalty)
DATA = DataService().generate("own", 200, 0.3, 0, 1, "", "sin(2 x) + x / 2")


def test_backpropagation_agrees_with_the_cost():
    numbers = np.random.default_rng(5).normal(size=NUMBERS)
    measured = []
    for i in range(NUMBERS):
        step = np.zeros(NUMBERS)
        step[i] = 1e-5
        up, down = (_cost(numbers + s * step, DATA.x, DATA.y, *KIND) for s in (1, -1))
        measured.append((up - down) / 2e-5)
    assert _slope(numbers, DATA.x, DATA.y, *KIND) == pytest.approx(np.array(measured), abs=1e-9)


def test_the_plane_goes_through_three_trained_networks():
    origin, directions, places = _plane(NETWORK, DATA)
    assert directions @ directions.T == pytest.approx(np.eye(2), abs=1e-12)
    for place in places:
        # The training has arrived: there is no slope left in any of the 19 directions.
        numbers = origin + place @ directions
        assert np.abs(_slope(numbers, DATA.x, DATA.y, *KIND)).max() < 1e-4
        w = place
        assert NETWORK.calculate_cost(DATA, w) == pytest.approx(
            float(_cost(numbers, DATA.x, DATA.y, *KIND)), rel=1e-12
        )


def test_between_two_results_lies_a_ridge():
    *_, places = _plane(NETWORK, DATA)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        between = NETWORK.calculate_cost(DATA, (places[i] + places[j]) / 2)
        assert between > 5 * NETWORK.calculate_cost(DATA, places[i])


def test_the_network_learns_the_rule():
    x = np.linspace(-1.5, 1.5, 30)
    predicted = NETWORK.predict_with(DATA, x, NETWORK.minimum(DATA))
    assert predicted == pytest.approx(np.sin(2 * x) + x / 2, abs=0.25)


def test_a_few_rows_stay_in_the_same_plane():
    rows = DATA.take(np.arange(20)).take(np.arange(10))
    assert rows.whole is DATA
    numbers = NETWORK._numbers(rows, 1.0, 2.0)
    assert numbers == pytest.approx(NETWORK._numbers(DATA, 1.0, 2.0))
    slope = NETWORK.calculate_gradient_at_point(rows, np.array([1.0, 2.0]))
    assert slope == pytest.approx(_plane(NETWORK, DATA)[1] @ _slope(numbers, rows.x, rows.y, *KIND))
    assert _predict(numbers, rows.x, NETWORK.activation).shape == (10,)
