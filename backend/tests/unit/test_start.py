"""The one-command start. Setting up is left out, because it downloads packages."""

import importlib.util
import socket
import threading
from pathlib import Path

import pytest
from werkzeug.serving import make_server

from app import create_app


@pytest.fixture
def start():
    path = Path(__file__).resolve().parents[3] / "start.py"
    spec = importlib.util.spec_from_file_location("start", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("address", ["127.0.0.1", "0.0.0.0"])
def test_another_port_when_the_usual_one_is_taken(start, monkeypatch, address):
    with socket.socket() as other:
        other.bind((address, 0))
        other.listen()
        taken = other.getsockname()[1]
        monkeypatch.setattr(start, "USUAL_PORT", taken)
        assert start.free_port() not in (0, taken)
    assert start.free_port() == taken


def test_only_our_backend_counts_as_ready(start):
    server = make_server("127.0.0.1", 0, create_app())
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        assert start.is_ready(server.port)
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
    assert not start.is_ready(server.port)
    with socket.socket() as silent:
        silent.bind(("127.0.0.1", 0))
        silent.listen()
        assert not start.is_ready(silent.getsockname()[1])
