# ML-ViSSim

An interactive 3D simulation that shows how a learning algorithm walks down a cost surface.
Made for students who want to see what gradient descent does, one step at a time.

| Folder | Contents |
|---|---|
| `PythonBackend/` | All calculations, behind a small HTTP interface |
| `UnityFrontend/` | The 3D client (Unity 6000.0.60f1) |
| `docx/` | Project proposal, requirements and design documents |

## Run the backend

Needs Python 3.12 or newer.

```sh
cd PythonBackend
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python app.py
```

It listens on `http://127.0.0.1:5000`. On a Mac, AirPlay Receiver uses the same port; switch it
off in System Settings if the backend does not start.

Then open `UnityFrontend/` in Unity and press Play.

## Tests

```sh
cd PythonBackend
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/ruff check . && .venv/bin/pytest -q
```

## How the backend is built

- `models/`: cost functions. A new one implements `BaseModel` and is registered in
  `models/__init__.py`.
- `algorithms/`: ways to walk over the surface. A new one implements `BaseAlgorithm` and is
  registered in `algorithms/__init__.py`.
- `services/`: datasets, the surface mesh and single steps.
- `api/`: reads requests and turns errors into JSON answers with a message.
