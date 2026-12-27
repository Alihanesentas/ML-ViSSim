import pytest

from app import create_app


@pytest.fixture(scope="session")
def client():
    return create_app().test_client()


@pytest.fixture
def post(client):
    """Send a JSON body and return the answer, which must be a good one."""

    def send(path, **body):
        answer = client.post(path, json=body)
        assert answer.status_code == 200, answer.get_json()
        return answer.get_json()

    return send


@pytest.fixture
def step(client):
    def send(**changes):
        body = {
            "model": "linear_regression",
            "data_id": "default_data",
            "algorithm": "GradientDescent",
            "current_w": [4.0, -6.0],
            "hyperparameters": {"learning_rate": 0.1},
        }
        return client.post("/calculate_next_step", json=body | changes)

    return send
