"""Scratch: numbers for the pictures, from real calculations."""
import json, os, sys, time
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[k] = "1"
PART = os.environ["PART"]
from pathlib import Path
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root / "backend"), str(root / ".github")]
import numpy as np
from algorithms import ALGORITHMS
from model_lab import *
from services.playground import walks
from services.playground.own_data import Shape, make
LOSS = "(p - y)^2 / 2"
out = {}
r = lambda a, n=5: json.loads(json.dumps(np.round(np.asarray(a, dtype=float), n).tolist()))
# ---- a wave that dies away
seen, _ = make("2 exp(-0.3 x) sin(2 x + 0.5)", 1, int(os.environ.get("ROWS", 300)), 0.12, 0, 3, 3, Shape(columns=(("x", 0.0, 8.0),)))
wave = Own("Your model", "a * exp(-b * x) * sin(c * x + d)", LOSS, {"a": 1, "b": 0.1, "c": 1.7, "d": 0}, ("x",), "LBFGS", {}, 100, 3)
for tune in [t for t, n in ((False, "wave"), (True, "wave_tuned")) if n == PART]:
    t = time.time(); f = fair_test(seen, [wave], ["guess", "linear", "poly", "near", "tree", "forest", "boost", "vector", "network"], scale=False, tune=tune)
    out["wave_tuned" if tune else "wave"] = f; print("NOTE wave", tune, round(time.time() - t, 1), [(l, round(np.mean(e), 4), round(np.std(e), 4), a and [round(a["low"], 3), round(a["high"], 3)]) for l, e, a in zip(f["labels"], f["errors"], f["against"])])
if PART == "why":
    starts = [wave.fit(seen, wave.begin(k)) for k in range(41)]
    out["starts"] = {"rmse": r([np.sqrt(2 * wave.model.calculate_cost(seen, w)) for w in starts]), "cost": r([wave.model.calculate_cost(seen, w) for w in starts]), "w": r(starts)}
    print("NOTE starts", sorted(out["starts"]["cost"]))
    line = np.linspace(0, 8, 321); LINE = Rows({"x": line}, np.zeros(321))
    w, memory, path, alg = wave.start, {}, [], ALGORITHMS.get("Adam")({"learning_rate": 0.05})
    path.append(w)
    for k in range(300):
        w = np.asarray(alg.step(wave.model, seen, w, k, memory), float); path.append(w)
    from sklearn.ensemble import GradientBoostingRegressor
    b = GradientBoostingRegressor(random_state=0).fit(seen.columns["x"][:, None], seen.y)
    stage = np.array(list(b.staged_predict(line[:, None])))
    out["why"] = {"x": r(seen.columns["x"]), "y": r(seen.y), "line": r(line), "clean": r(2 * np.exp(-0.3 * line) * np.sin(2 * line + 0.5)),
      "own": {str(k): r(wave.model.predict(LINE, path[k])) for k in range(0, 301, 5)}, "weights": {str(k): r(path[k]) for k in range(0, 301, 5)}, "boost": {str(k): r(stage[k - 1]) for k in range(1, 101)}, "best": r(starts[int(np.argmin(out["starts"]["cost"]))])}
    out["why"]["trainown"] = float(np.sqrt(np.mean((wave.model.predict(seen, path[-1]) - seen.y) ** 2))); out["why"]["trainboost"] = float(np.sqrt(np.mean((b.predict(seen.columns["x"][:, None]) - seen.y) ** 2)))
# ---- a table of 442 people
from sklearn.datasets import load_diabetes
d = load_diabetes(scaled=False); names = tuple(n if n != "s5" else "s5" for n in d.feature_names)
people = Rows({n: d.data[:, k] for k, n in enumerate(names)}, d.target)
f1 = "w0 + w1*bmi + w2*bp + w3*s5 + w4*sex + w5*s3 + w6*bmi*bp"
own = Own("Your model", f1, LOSS, dict.fromkeys([f"w{k}" for k in range(7)], 0.0), names, "LBFGS", {}, 60, 1)
for tune in [t for t, n in ((False, "people"), (True, "people_tuned")) if n == PART]:
    t = time.time(); f = fair_test(people, [own], ["guess", "linear", "ridge", "near", "tree", "forest", "boost", "vector", "network"], tune=tune)
    out["people_tuned" if tune else "people"] = f; print("NOTE people", tune, round(time.time() - t, 1), [(l, round(np.mean(e), 2), round(np.std(e), 2), a and [round(a["low"], 2), round(a["high"], 2), a["wins"]]) for l, e, a in zip(f["labels"], f["errors"], f["against"])], [round(s, 2) for s in f["seconds"]])
if PART == "why":
    small = people.take(np.random.default_rng(1).permutation(442)[:40])
    f = fair_test(small, [own], ["guess", "linear", "forest"]); out["few"] = f; print("NOTE few", [(l, round(np.mean(e), 2), a and [round(a["low"], 2), round(a["high"], 2)]) for l, e, a in zip(f["labels"], f["errors"], f["against"])])
text = json.dumps(out)
import base64, zlib
z = base64.b64encode(zlib.compress(text.encode(), 9)).decode()
for k in range(0, len(z), 20000): print(f"PART {PART}.json.z", z[k:k + 20000])
