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

## How exact it is

- Every step also returns `gradient_norm`, `excess_cost` (height above the lowest possible cost) and
  `converged`. A walk has arrived when the ground is flat, with a slope below 1e-6. Watching the cost
  is not enough: with a learning rate of 0.001 it changes by less than 0.0001 per step long before
  the lowest point, at 1.5 times the lowest cost.
- `GET /analyze` returns the lowest point, the curvature, the largest learning rate that still
  works, and how well the slope formula agrees with the cost itself.
- `GET /get_cost_surface?resolution=20&bound=10` also returns `accuracy`: how far the flat triangles
  lie from the true surface. With 20 points per side that is up to 0.28, three times the lowest cost
  of the default data; with 100 points it is 0.01.

## How the backend is built

- `models/`: cost functions. A new one implements `BaseModel` and is registered in
  `models/__init__.py`.
- `algorithms/`: ways to walk over the surface. A new one implements `BaseAlgorithm` and is
  registered in `algorithms/__init__.py`.
- `services/`: datasets, the surface mesh and single steps.
- `api/`: reads requests and turns errors into JSON answers with a message.
