"""The test of a typed-in model against ready ones."""

import numpy as np
import pytest
from scipy import stats
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from algorithms import ALGORITHMS
from app import create_app
from core.errors import InvalidInput
from services.playground import fair_test, own_data
from services.playground.fair_test import Test, judge, splits
from services.playground.own_data import Rows, make
from services.playground.own_model import Formulas, OwnModel
from services.playground.ready_models import READY, fitting, predicted, stages

SQUARED = "(p - y)^2 / 2"
# pytest would take it for a test.
Test.__test__ = False


@pytest.fixture(scope="module")
def people():
    x, y = load_diabetes(return_X_y=True, scaled=False)
    return Rows({f"c{k}": x[:, k] for k in range(x.shape[1])}, y)


def lbfgs():
    return ALGORITHMS.get("LBFGS")({})


def linear(names):
    formulas = Formulas(" + ".join(["w", *(f"w_{n}*{n}" for n in names)]), SQUARED, tuple(names))
    return OwnModel(formulas, formulas.weights, {})


# ---- The splits


def test_every_row_is_held_back_once_in_every_round():
    y = np.random.default_rng(0).normal(size=53)
    cuts = splits(y, Test(folds=5, rounds=3))
    assert len(cuts) == 15
    for k in range(3):
        held = np.concatenate([new for _seen, new in cuts[5 * k : 5 * k + 5]])
        assert sorted(held) == list(range(53))
    for seen, new in cuts:
        assert not set(seen) & set(new) and len(seen) + len(new) == 53
        assert len(new) in (10, 11)
    # Another round is another cut.
    assert {*cuts[0][1]} != {*cuts[5][1]}


def test_every_part_has_its_share_of_both_classes():
    y = (np.arange(100) < 20).astype(float)
    for _seen, new in splits(y, Test(folds=5, rounds=2)):
        assert y[new].sum() == 4


def test_the_last_rows_are_foretold_from_those_before():
    cuts = splits(np.arange(100.0), Test(folds=5, hold="last"))
    assert [(seen[-1], new[0], new[-1]) for seen, new in cuts] == [
        (49, 50, 59),
        (59, 60, 69),
        (69, 70, 79),
        (79, 80, 89),
        (89, 90, 99),
    ]


def test_too_few_rows_and_too_many_splits_are_refused():
    with pytest.raises(InvalidInput, match="at least 20 rows"):
        splits(np.arange(19.0), Test())
    with pytest.raises(InvalidInput, match="More than 100 splits"):
        splits(np.arange(50.0), Test(folds=10, rounds=11))


# ---- Nothing of the held-back rows is known before


def test_the_rows_held_back_change_nothing_in_what_is_learned(people):
    """Other values in them move neither the scale, nor the chosen settings, nor an answer."""
    test, cut = Test(scaled=True, starts=2), splits(people.y, Test())[3]
    seen, new = cut
    wild = people.y.copy()
    wild[new] = -1000 * wild[new] + 7
    other = Rows(people.columns, wild)
    model = linear(people.columns)
    first = np.zeros(len(model.learned))
    for work in (
        lambda rows: fair_test.own(model, lbfgs, first, 40, 0, rows, cut, 3, test),
        *(lambda rows, n=n: fair_test.ready(n, rows, cut, 3, test) for n in READY),
    ):
        one, two = work(people), work(other)
        assert one.get("settings") == two.get("settings")
        said = np.array(one["off"]) + people.y[new], np.array(two["off"]) + wild[new]
        assert said[0] == pytest.approx(said[1], abs=1e-7)


# ---- The numbers are those of scikit-learn


def test_a_line_of_ones_own_is_the_linear_regression_of_scikit_learn(people):
    test = Test(scaled=True)
    cuts = splits(people.y, test)
    x = np.column_stack(list(people.columns.values()))
    right = -cross_val_score(
        LinearRegression(), x, people.y, cv=cuts, scoring="neg_root_mean_squared_error"
    )
    ready = [fair_test.ready("linear", people, c, k, test)["error"] for k, c in enumerate(cuts)]
    assert ready == pytest.approx(right, rel=1e-10)
    model = linear(people.columns)
    first = np.zeros(len(model.learned))
    mine = [
        fair_test.own(model, lbfgs, first, 150, 0, people, c, k, test)["error"]
        for k, c in enumerate(cuts[:4])
    ]
    assert mine == pytest.approx(right[:4], rel=1e-5)


def test_two_classes_are_judged_by_the_share_of_wrong_answers():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(200, 2))
    y = (x[:, 0] - 0.5 * x[:, 1] + 0.6 * rng.normal(size=200) > 0.4).astype(float)
    rows, test = Rows({"x1": x[:, 0], "x2": x[:, 1]}, y), Test(tuned=False)
    cuts = splits(y, test)
    line = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    right = 1 - cross_val_score(line, x, y, cv=cuts)
    ready = [fair_test.ready("linear", rows, c, k, test)["error"] for k, c in enumerate(cuts)]
    assert ready == pytest.approx(right)
    # The same as a formula, once with a score and once with a chance as its answer.
    for formula, loss in (
        ("w0 + w1*x1 + w2*x2", "softplus(p) - y*p + 0.003 * (w1^2 + w2^2)"),
        ("sigmoid(w0 + w1*x1 + w2*x2)", "-y*log(p) - (1 - y)*log(1 - p) + 0.003 * (w1^2 + w2^2)"),
    ):
        formulas = Formulas(formula, loss, ("x1", "x2"))
        model = OwnModel(formulas, formulas.weights, {})
        mine = [
            fair_test.own(model, lbfgs, np.zeros(3), 60, 0, rows, c, k, test)["error"]
            for k, c in enumerate(cuts)
        ]
        assert np.mean(mine) == pytest.approx(np.mean(right), abs=0.01)


def test_a_line_that_was_fitted_to_0_and_1_says_1_from_the_middle_on():
    p, y = np.array([-0.1, 0.2, 0.4, 0.6, 1.1]), np.array([0, 0, 0, 1, 1])
    assert fair_test.border(p, y) == 0.5
    assert fair_test.border(np.array([-3, -1, -0.2, 0.2, 4]), y) == 0


# ---- Settings and starts


def test_a_ready_model_with_tried_settings_is_not_beaten_by_bad_luck_with_them(people):
    """The usual network is worse on this table than always saying the mean. That is no rival."""
    cuts = splits(people.y, Test())[:3]
    usual, tuned, mean = (
        np.mean([fair_test.ready(n, people, c, k, t)["error"] for k, c in enumerate(cuts)])
        for n, t in (("network", Test(tuned=False)), ("network", Test()), ("guess", Test()))
    )
    assert tuned < mean < usual


def test_more_starts_find_the_way_out_of_a_wrong_valley():
    rows = make("2 exp(-0.3 x) sin(2 x + 0.5)", 1, 120, 0.1, 0, 3, 0)[0]
    formulas = Formulas("a * exp(-b * x) * sin(c * x + d)", SQUARED, ("x",))
    model, cut = OwnModel(formulas, formulas.weights, {}), splits(rows.y, Test())[0]
    first = np.array([1, 0.1, 7.0, 0])
    alone, many = (
        fair_test.own(model, lbfgs, first, 100, 0, rows, cut, 0, Test(starts=n, scaled=False))
        for n in (1, 10)
    )
    assert many["error"] < 0.15 < 5 * many["error"] < alone["error"]


def test_a_model_that_runs_away_has_no_error():
    rows = make("x^2", 1, 50, 0.1, 0, 3, 0)[0]
    formulas = Formulas("a * x^2 + b", SQUARED, ("x",))
    model, cut = OwnModel(formulas, formulas.weights, {}), splits(rows.y, Test())[0]
    wild = lambda: ALGORITHMS.get("GradientDescent")({"learning_rate": 50})  # noqa: E731
    got = fair_test.own(model, wild, np.ones(2), 200, 0, rows, cut, 0, Test())
    assert got == {"error": None, "off": None}


def test_a_model_that_is_still_on_its_way_is_told_so(people):
    model, cut = linear(people.columns), splits(people.y, Test())[0]
    first = np.zeros(len(model.learned))
    adam = lambda: ALGORITHMS.get("Adam")({"learning_rate": 0.1})  # noqa: E731
    slow = fair_test.own(model, adam, first, 200, 0, people, cut, 0, Test())
    done = fair_test.own(model, lbfgs, first, 200, 0, people, cut, 0, Test())
    assert slow["moving"] is True and done["moving"] is False
    assert slow["error"] > 2 * done["error"]


@pytest.mark.parametrize("classes", [False, True])
@pytest.mark.parametrize("name", READY)
def test_every_ready_model_learns_something(name, classes):
    if not fitting(name, 2, classes):
        return
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, (300, 2))
    y = 2 * x[:, 0] + x[:, 1]
    y = (y > 0).astype(float) if classes else y
    for given in READY[name].values_for(2):
        p = predicted(name, given, classes, 0, x[:200], y[:200], x[200:])
        error = fair_test.error_of(p, y[200:], classes)
        guess = min(y[200:].mean(), 1 - y[200:].mean()) if classes else y[200:].std()
        assert error < 0.75 * guess or name == "guess"


# ---- Watching them learn


@pytest.mark.parametrize("classes", [False, True])
@pytest.mark.parametrize("name", READY)
def test_the_last_step_that_is_shown_is_the_model_that_was_tested(name, classes):
    if not fitting(name, 2, classes):
        return
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, (120, 2))
    y = 2 * x[:, 0] * x[:, 1] + x[:, 1]
    y = (y > 0).astype(float) if classes else y
    for given in READY[name].values_for(2):
        _word, steps = stages(name, given, classes, 0, x[:90], y[:90], x)
        whole = predicted(name, given, classes, 0, x[:90], y[:90], x)
        assert steps[-1][1] == pytest.approx(whole, abs=1e-9)
        assert [at for at, _p in steps] == sorted(at for at, _p in steps)


def test_the_learning_of_ones_own_model_ends_at_its_error(people):
    model, test = linear(people.columns), Test()
    cut, first = splits(people.y, test)[0], np.zeros(len(model.learned))
    told = fair_test.watch_own(model, lbfgs, first, 80, 0, people, cut, "c2", test)
    tested = fair_test.own(model, lbfgs, first, 80, 0, people, cut, 0, test)
    last = told["frames"][-1]
    assert last["new"] == pytest.approx(tested["error"]) and len(last["line"]) == fair_test.LINE
    assert told["frames"][0]["at"] == 0 and len(told["frames"]) <= fair_test.FRAMES
    # Over one column a plane is a line, whatever the scale of the columns is.
    assert np.diff(last["line"], 2) == pytest.approx(0, abs=1e-8)
    # The start that was best in the test is the one that is shown.
    waves = Rows(people.columns, np.sin(3 * people.columns["c2"]))
    formulas = Formulas("a * sin(b * c2 + c)", SQUARED, tuple(people.columns))
    bent = OwnModel(formulas, formulas.weights, {})
    many = Test(starts=6, spread=4)
    one = fair_test.own(bent, lbfgs, np.ones(3), 80, 0, waves, cut, 0, many)
    seen = fair_test.watch_own(bent, lbfgs, np.ones(3), 80, 0, waves, cut, "c2", many, one["begun"])
    assert seen["frames"][-1]["new"] == pytest.approx(one["error"]) and 1 <= one["alike"] <= 6
    ready = fair_test.watch_ready("forest", {"min_samples_leaf": 3}, people, cut, "c2", 0)
    errors = [one["new"] for one in ready["frames"]]
    assert ready["word"] == "trees" and errors[-1] < errors[0]


# ---- What is more than luck


def test_the_interval_is_the_one_of_nadeau_and_bengio():
    rng = np.random.default_rng(0)
    a, b = rng.normal(1, 0.1, 20), rng.normal(1.2, 0.1, 20)
    first, other = judge([a.tolist(), b.tolist()], 0.25)
    assert first["against"] is None and first["mean"] == pytest.approx(a.mean())
    far, got = b - a, other["against"]
    wide = stats.t.ppf(0.975, 19) * np.sqrt((1 / 20 + 0.25) * far.var(ddof=1))
    assert (got["low"], got["high"]) == pytest.approx((far.mean() - wide, far.mean() + wide))
    assert got["wins"] == (far > 0).sum()
    # With more rivals each interval is wider, because one of them can win by luck.
    three = judge([a.tolist(), b.tolist(), b.tolist(), b.tolist()], 0.25)[1]["against"]
    assert three["low"] < got["low"] and three["high"] > got["high"]


def test_a_split_without_an_answer_takes_the_interval_away():
    told = judge([[1, 2, 3, 4], [2, None, 4, 5.5]], 0.25)
    assert told[1]["failed"] == 1 and told[1]["against"] is None
    assert told[1]["mean"] == pytest.approx(11.5 / 3)


def test_models_that_are_equally_good_are_rarely_told_apart():
    """Two columns that say equally much about y, on 300 tables. The plain interval would claim a
    difference in about a third of them."""
    claimed, plain = 0, 0
    for k in range(300):
        rng = np.random.default_rng(k)
        x = rng.normal(size=(60, 2))
        y = x.sum(axis=1) + 0.5 * rng.normal(size=60)
        errors = [[], []]
        for seen, new in splits(y, Test(seed=k)):
            for j in (0, 1):
                line = np.polyfit(x[seen, j], y[seen], 1)
                errors[j].append(
                    float(np.sqrt(np.mean((np.polyval(line, x[new, j]) - y[new]) ** 2)))
                )
        got = judge(errors, 0.25)[1]["against"]
        claimed += got["low"] > 0 or got["high"] < 0
        far = np.subtract(errors[1], errors[0])
        plain += abs(far.mean()) > stats.t.ppf(0.975, 19) * far.std(ddof=1) / 20**0.5
    assert claimed / 300 < 0.09 < 0.25 < plain / 300


# ---- Over HTTP

BODY = {
    "formula": "a * exp(-b * x) * sin(c * x + d)",
    "loss": SQUARED,
    "weights": {"a": 1, "b": 0.1, "c": 1.7, "d": 0},
    "walkers": [{"algorithm": "LBFGS", "settings": {}}],
    "steps": 60,
    "data": {"formula": "2 exp(-0.3 x) sin(2 x + 0.5)", "rows": 150, "noise": 0.1},
    "test": {"folds": 5, "rounds": 1},
    "rivals": ["guess", "linear", "tree"],
}


@pytest.fixture(scope="module")
def client():
    return create_app().test_client()


def test_a_whole_test_over_http(client):
    plan = client.post("/begin_test", json=BODY).get_json()
    assert (plan["rows"], plan["splits"], plan["seen"], plan["weights"]) == (150, 5, 120, 4)
    assert plan["classes"] is False and plan["twice"] == 0
    assert len(plan["columns"]["x"]) == len(plan["y"]) == 150
    assert [one["name"] for one in plan["ready"]] == list(READY)
    parts = [client.post("/test_split", json=BODY | {"split": k}).get_json() for k in range(5)]
    assert sorted(i for one in parts for i in one["unseen"]) == list(range(150))
    errors = [[one["models"][m]["error"] for one in parts] for m in range(4)]
    shown = client.post("/watch_model", json=BODY | {"watch": "own"}).get_json()
    assert shown["frames"][-1]["new"] == pytest.approx(errors[0][0])
    assert len(shown["places"]) == len(shown["frames"][0]["line"])
    body = {"errors": errors, "share": 30 / 120}
    mine, *others = client.post("/judge_test", json=body).get_json()["models"]
    assert mine["mean"] < 0.13
    assert all(one["against"]["mean"] > 0 and one["against"]["wins"] == 5 for one in others)
    assert others[0]["against"]["low"] > 0


def test_the_choice_of_a_model_never_sees_the_test_rows(client):
    rng = np.random.default_rng(0)
    x = rng.normal(50, 10, 60)
    lines = [f"{a:.4f},{3 * a + rng.normal():.4f}" for a in x]
    content = "\n".join(["size,price", *lines, lines[0]])
    body = {
        "formula": "a + b*size",
        "loss": SQUARED,
        "walkers": [{"algorithm": "LBFGS", "settings": {}}],
        "data": {"kind": "table", "content": content, "target": "price"},
        "rivals": ["linear"],
    }
    plan = client.post("/begin_test", json=body).get_json()
    held, rest = own_data.held_back(61, 0.2, 0)
    assert (plan["rows"], plan["splits"], held.size) == (rest.size, 20, 12)
    mine, line = client.post("/test_split", json=body).get_json()["models"]
    assert mine["error"] == pytest.approx(line["error"], rel=1e-4)

    # Whatever stands in the test rows, nothing of the choice changes.
    cells = content.split("\n")
    for row in held:
        cells[row + 1] = "1e6,-1e9"
    other = body | {"data": body["data"] | {"content": "\n".join(cells)}}
    again = [client.post(path, json=other).get_json() for path in ("/begin_test", "/test_split")]
    first = [client.post(path, json=body).get_json() for path in ("/begin_test", "/test_split")]
    assert first[0] == again[0]
    for one, two in zip(first[1]["models"], again[1]["models"], strict=True):
        assert (one["error"], one["off"]) == (two["error"], two["off"])

    # They are asked at the end, by models that have learned all the others.
    end, poor = (client.post("/final_test", json=b).get_json() for b in (body, other))
    assert (end["seen"], end["unseen"]) == (rest.size, held.size)
    assert end["models"][0]["error"] == pytest.approx(end["models"][1]["error"], rel=1e-4)
    assert end["models"][0]["error"] < 3 and poor["models"][0]["error"] > 1e6


@pytest.mark.parametrize(
    "path, change, said",
    [
        ("begin_test", {"loss": "p^2"}, "learns y"),
        ("begin_test", {"data": {"formula": "x", "rows": 12}}, "at least 20 rows"),
        ("begin_test", {"test": {"folds": 1}}, "folds must be"),
        ("test_split", {"split": 5}, "split must be"),
        ("test_split", {"rivals": ["magic"]}, "rivals must be"),
        ("test_split", {"walkers": []}, "walkers must begin"),
        ("watch_model", {"watch": "tree", "values": {"max_depth": 77}}, "not tested with"),
        ("watch_model", {"column": "z"}, "column must be"),
        ("judge_test", {"errors": [[1, 2], [1]]}, "same splits"),
        ("judge_test", {"errors": [[-1]]}, "error must be"),
    ],
)
def test_what_cannot_be_tested_is_said(client, path, change, said):
    answer = client.post(f"/{path}", json=BODY | change)
    assert answer.status_code == 400 and said in answer.get_json()["error"]
