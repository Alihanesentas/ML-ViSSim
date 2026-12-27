"""Starts ML-ViSSim and opens it in the browser: `python3 start.py`

The first start sets everything up inside PythonBackend/.venv. That needs the internet once.
"""

import json
import os
import socket
import subprocess
import sys
import time
import venv
import webbrowser
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

BACKEND = Path(__file__).resolve().parent / "PythonBackend"
ENVIRONMENT = BACKEND / ".venv"
PYTHON = ENVIRONMENT / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
# Written last, so that a setup that was interrupted is done again.
DONE = ENVIRONMENT / "ready-for.txt"
USUAL_PORT = 5000  # The Unity client looks here.


def set_up() -> None:
    wanted = (BACKEND / "requirements.txt").read_text()
    if DONE.exists() and DONE.read_text() == wanted:
        return
    print("Setting up. This takes a few minutes, but only once.", flush=True)
    if not PYTHON.exists():
        venv.create(ENVIRONMENT, with_pip=True)
    # An environment made by another tool, such as uv, has no pip.
    if subprocess.run([PYTHON, "-m", "pip", "--version"], capture_output=True).returncode:
        subprocess.run([PYTHON, "-m", "ensurepip"], check=True, stdout=subprocess.DEVNULL)
    install = [PYTHON, "-m", "pip", "install", "--quiet", "--disable-pip-version-check"]
    subprocess.run([*install, "-r", BACKEND / "requirements.txt"], check=True)
    DONE.write_text(wanted)


def is_ready(port: int) -> bool:
    try:
        with urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as answer:
            return json.load(answer) == {"status": "ready"}
    except (URLError, OSError, ValueError):
        return False


def free_port() -> int:
    """The usual port, or another one if a program has it. On a Mac that is often AirPlay."""
    for port in (USUAL_PORT, 0):
        with socket.socket() as probe:
            # Something may listen on all addresses, which does not always stop us from binding.
            if port and probe.connect_ex(("127.0.0.1", port)) == 0:
                continue
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                continue
            return probe.getsockname()[1]
    raise SystemExit("There is no free port on this computer")


def main() -> None:
    if sys.version_info < (3, 12):  # noqa: UP036, older ones do start this file
        raise SystemExit(f"ML-ViSSim needs Python 3.12 or newer. This is {sys.version.split()[0]}.")
    if is_ready(USUAL_PORT):
        print("ML-ViSSim is running already.")
        webbrowser.open(f"http://127.0.0.1:{USUAL_PORT}")
        return
    try:
        set_up()
    except subprocess.CalledProcessError:
        raise SystemExit("The setup failed. Is this computer connected to the internet?") from None
    port = free_port()
    backend = subprocess.Popen([PYTHON, "app.py", "--quiet", "--port", str(port)], cwd=BACKEND)
    try:
        while not is_ready(port):
            if backend.poll() is not None:
                raise SystemExit("The backend stopped. The lines above say why.")
            time.sleep(0.2)
        address = f"http://127.0.0.1:{port}"
        print(f"ML-ViSSim runs at {address}\nPress Ctrl+C here to stop it.")
        if port != USUAL_PORT:
            print(f"Port {USUAL_PORT} is taken, so the Unity client cannot connect.")
        webbrowser.open(address)
        backend.wait()
    except KeyboardInterrupt:
        pass
    finally:
        backend.terminate()
        backend.wait()


if __name__ == "__main__":
    main()
