"""Uses the package of a release the way a person does: unpack it somewhere, start it, ask it.

python .github/try_package.py ml-vissim-0.1.0.zip
"""

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

WALK = {
    "model": "linear_regression",
    "data_id": "default_data",
    "algorithm": "GradientDescent",
    "start": [4.0, -6.0],
    "hyperparameters": {"learning_rate": 0.1},
}


def ask(address: str, body: dict | None = None) -> bytes:
    given = body and json.dumps(body).encode()
    request = Request(address, given, {"Content-Type": "application/json"})
    with urlopen(request, timeout=60) as answer:
        return answer.read()


def main(package: str) -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        with ZipFile(package) as archive:
            archive.extractall(folder)
        (home,) = Path(folder).iterdir()
        # No window should open here.
        environment = os.environ | {"BROWSER": "true", "PYTHONUNBUFFERED": "1"}
        start = [sys.executable, "start.py"]
        app = subprocess.Popen(
            start, cwd=home, env=environment, stdout=subprocess.PIPE, text=True, encoding="utf-8"
        )
        try:
            address = None
            for line in app.stdout:
                print(line, end="")
                if found := re.search(r"runs at (http://\S+)", line):
                    address = found[1]
                    break
            assert address, "It did not start"
            page = ask(address).decode()
            for name in re.findall(r'(?:src|href)="([^"]+\.(?:js|css|svg))"', page):
                assert ask(f"{address}/{name}"), name
            run = json.loads(ask(f"{address}/run_simulation", WALK))
            assert run["stopped"] == "minimum", run["stopped"]
        finally:
            stop(app)
    print("The package works.")


def stop(app: subprocess.Popen) -> None:
    """Stops start.py together with the backend it has started."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(app.pid)], capture_output=True)
    else:
        subprocess.run(["pkill", "-P", str(app.pid)])
        app.terminate()
    app.wait()


if __name__ == "__main__":
    main(sys.argv[1])
