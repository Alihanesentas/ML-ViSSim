"""The ten classifiers against scikit-learn, and what their steps promise."""

from base64 import b64decode

import numpy as np
import pytest
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from sklearn.linear_model import Perceptron
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from app import create_app
from core.errors import InvalidInput
from services.borders import border_service, border_steps, border_trees
from services.borders.border_service import Mix, judge, learn, make_classes
from services.borders.border_steps import METHODS, Learner

SHAPES = ("moons", "circles", "squares", "spirals")


def data(kind="moons", rows=160, seed=3, wrong=0.05):
    made = make_classes(Mix(kind=kind, rows=rows, noise=0.2, wrong=wrong, seed=seed, apart=0))
    return made.x, made.y


def places():
    return border_service.field(2.0, 25)


def end(x, y, asked, learner):
    """The scores and the words of the last step."""
    score, told = border_trees.last(METHODS[learner.method][1](x, y, asked, learner, 3.0))
    return (score() if callable(score) else score), told


def numbers(text, kind="<i2"):
    return np.frombuffer(b64decode(text), dtype=kind)


@pytest.mark.parametrize("kind", SHAPES)
@pytest.mark.parametrize(
    ("learner", "reference"),
    [
        (Learner("naive"), GaussianNB()),
        (Learner("linear"), LinearDiscriminantAnalysis()),
        (Learner("square"), QuadraticDiscriminantAnalysis()),
        (Learner("nearest", neighbours=7), KNeighborsClassifier(7)),
    ],
)  # fmt: skip
def test_the_chances_are_those_of_scikit_learn(kind, learner, reference):
    x, y = data(kind)
    chance = reference.fit(x, y).predict_proba(places())[:, 1]
    score, _ = end(x, y, places(), learner)
    assert (score + 1) / 2 == pytest.approx(chance, abs=1e-6)


def same_places(x, y, learner, make):
    """The largest share of places where a tree of scikit-learn says the same.

    Of two cuts that are equally good it takes one by chance, so it gets a few tries.
    """
    score, _ = end(x, y, places(), learner)
    best = 0
    for state in range(200):
        chance = make(state).fit(x, y).predict_proba(places())[:, 1]
        best = max(best, np.isclose((score + 1) / 2, chance, atol=1e-6).mean())
        if best == 1:
            break
    return best


@pytest.mark.parametrize("kind", SHAPES)
def test_the_trees_are_those_of_scikit_learn(kind):
    x, y = data(kind)
    for depth, least in ((3, 1), (4, 1), (12, 5)):
        learner = Learner("tree", depth=depth, least=least)
        kept = {"max_depth": depth, "min_samples_leaf": least}
        same = same_places(
            x, y, learner, lambda s, k=kept: DecisionTreeClassifier(random_state=s, **k)
        )
        # On the four corners some cuts are equally good. Which of them scikit-learn takes hangs on
        # the last digit, and so on the processor.
        assert same > 0.9 if kind == "squares" else same == 1


@pytest.mark.parametrize("kind", SHAPES)
def test_gradient_boosting_loses_as_much_as_in_scikit_learn(kind):
    """After every tree. Its places can differ where two cuts are equally good."""
    x, y = data(kind)
    learner = Learner("gradient", depth=2, trees=30, rate=0.2)
    walk = border_steps.gradient_boosting(x, y, places(), learner, 3.0)
    losses = [told["loss"] for _, told in walk]
    kept = {"max_depth": 2, "n_estimators": 30, "learning_rate": 0.2}
    reference = GradientBoostingClassifier(random_state=0, **kept).fit(x, y)
    # On the ring two cuts of the second tree are equally good. scikit-learn takes the other.
    near = 0.04 if kind == "circles" else 1e-9
    # scikit-learn counts the loss twice.
    assert losses[1:] == pytest.approx(reference.train_score_ / 2, rel=near)


@pytest.mark.parametrize("kind", ["moons", "spirals"])
@pytest.mark.parametrize(
    ("learner", "reference"),
    [
        (Learner("street", kernel="line", cost=0.5), SVC(kernel="linear", C=0.5)),
        (Learner("street", kernel="round", cost=3, narrow=2), SVC(C=3, gamma=2)),
        (
            Learner("street", kernel="power", cost=1, narrow=0.5, degree=3),
            SVC(kernel="poly", C=1, gamma=0.5, coef0=1, degree=3),
        ),
    ],
)
def test_the_street_is_that_of_libsvm(kind, learner, reference, monkeypatch):
    monkeypatch.setattr(border_steps, "CLOSE_ENOUGH", 1e-6)
    x, y = data(kind)
    reference.set_params(tol=1e-6).fit(x, y)
    score, told = end(x, y, places(), learner)
    assert 2 * score == pytest.approx(reference.decision_function(places()), abs=1e-4)
    held = np.zeros(len(x))
    held[reference.support_] = np.abs(reference.dual_coef_[0])
    assert told["weights"] == pytest.approx(held, abs=1e-3 * learner.cost)
    assert (told["weights"] * (2 * y - 1)).sum() == pytest.approx(0, abs=1e-9)
    assert told["gap"] <= border_steps.CLOSE_ENOUGH


def test_every_step_of_the_street_makes_the_goal_better():
    x, y = data()
    learner = Learner("street", cost=2, narrow=2)
    signs, alike = 2 * y - 1, border_steps.kernel_of(learner, x, x)
    goals = []
    for _, told in border_steps.support_vectors(x, y, places(), learner, 2.0):
        held = told["weights"] * signs
        goals.append(told["weights"].sum() - 0.5 * held @ alike @ held)
    assert np.diff(goals).min() > -1e-9


@pytest.mark.parametrize("kind", ["clouds", "moons"])
def test_the_perceptron_makes_the_same_corrections(kind):
    x, y = data(kind, wrong=0)
    learner = Learner("perceptron", rounds=8, seed=5)
    order = np.random.default_rng(5).permutation(len(x))
    reference = Perceptron(shuffle=False, max_iter=8, tol=None).fit(x[order], y[order])
    _, told = end(x, y, places(), learner)
    assert told["line"] == pytest.approx([*reference.coef_[0], reference.intercept_[0]])


@pytest.mark.parametrize("kind", SHAPES)
def test_ada_boost_judges_like_scikit_learn(kind):
    x, y = data(kind, seed=4)
    reference = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=25)
    reference.fit(x, y)
    learner = Learner("ada", trees=25)
    walk = list(border_steps.ada_boost(x, y, places(), learner, 2.0))
    ours = [told["error"] for _, told in walk]
    same = np.isclose(ours, reference.estimator_errors_[: len(ours)], atol=1e-9)
    # The rows of a tie are told apart by chance in scikit-learn, and everything after it differs.
    first = len(ours) if same.all() else int(same.argmin())
    assert first >= 3
    assert abs(((walk[-1][0] > 0) != reference.predict(places())).mean()) < 0.1


def test_every_tree_of_the_forest_is_a_tree_of_its_drawn_points():
    x, y = data()
    learner = Learner("forest", trees=1, depth=5, axes=2, seed=9)
    rows = np.random.default_rng(9).integers(0, len(x), len(x))
    reference = DecisionTreeClassifier(max_depth=5, random_state=0).fit(x[rows], y[rows])
    score, told = end(x, y, places(), learner)
    near = np.isclose((score + 1) / 2, reference.predict_proba(places())[:, 1])
    assert near.mean() > 0.97
    out = np.setdiff1d(np.arange(len(x)), rows)
    assert told["unseen"] == pytest.approx(reference.score(x[out], y[out]), abs=0.05)


def test_the_first_cut_is_the_best_of_all_cuts():
    """Every possible cut is tried, one after the other."""
    x, y = data(rows=60)

    def impurity(rows):
        return 2 * y[rows].mean() * (1 - y[rows].mean()) * rows.sum()

    everyone = np.ones(len(x), dtype=bool)
    best = max(
        impurity(everyone) - impurity(x[:, a] <= at) - impurity(x[:, a] > at)
        for a in (0, 1)
        for at in np.sort(x[:, a])[:-1]
    )
    walk = border_steps.one_tree(x, y, places(), Learner("tree"), 2.0)
    next(walk)
    _, told = next(walk)
    assert told["cut"]["gain"] == pytest.approx(best / len(x))


def test_points_that_are_read_later_do_not_change_an_earlier_step():
    x, y = data(rows=80)
    for method in ("naive", "linear", "square", "nearest"):
        walk = METHODS[method][1](x, y, places(), Learner(method), 2.0)
        score, told = next(s for s in walk if s[1]["read"] == 30)
        alone, _ = end(x[:30], y[:30], places(), Learner(method))
        assert score() == pytest.approx(alone)


@pytest.mark.parametrize("method", METHODS)
def test_the_answer_holds_every_step_with_its_picture(method):
    classes = make_classes(Mix(rows=90, wrong=0.1, added=((1.9, 1.9, 1),)))
    found = learn(classes, Learner(method, trees=12, rounds=3))
    frames, side = found["frames"], found["side"]
    scores = numbers(found["scores"]).reshape(len(frames), 91)
    field = numbers(found["field"]).reshape(len(frames), side, side)
    right = (scores[-1] > 0) == (classes.y > 0)
    assert frames[-1]["test"] == pytest.approx(right[classes.test].mean())
    assert frames[-1]["train"] == pytest.approx(right[~classes.test].mean())
    assert classes.test.sum() == 27
    assert not classes.test[-1]  # an added point is always learned from
    assert [f["step"] for f in frames] == sorted({f["step"] for f in frames})
    assert frames[-1]["step"] == found["steps"]
    # The picture and the points come from the same border.
    line = np.linspace(-found["reach"], found["reach"], side)
    column = np.abs(line - classes.x[:, :1]).argmin(axis=1)
    row = np.abs(-line - classes.x[:, 1:]).argmin(axis=1)
    assert ((field[-1][row, column] > 0) == (scores[-1] > 0)).mean() > 0.85
    weights = numbers(found["weights"], "<f4")
    if method in ("street", "ada", "gradient"):
        assert weights.size == len(frames) * (~classes.test).sum()
    short = judge(classes, Learner(method, trees=12, rounds=3))
    assert (short["train"], short["test"]) == (frames[-1]["train"], frames[-1]["test"])
    assert learn(classes, Learner(method, trees=12, rounds=3)) == found


def test_only_some_of_many_steps_are_kept():
    assert border_service._kept(40, 100) == list(range(40))
    kept = border_service._kept(5000, 100)
    assert kept[0] == 0 and kept[-1] == 4999 and len(kept) <= 100


def test_what_cannot_be_learned_is_said():
    with pytest.raises(InvalidInput, match="both classes"):
        learn(make_classes(Mix(kind="own", added=((0, 0, 1), (1, 1, 1)))), Learner())
    few = make_classes(Mix(kind="own", added=((0, 0, 1), (1, 1, 0), (1, 0, 0))))
    with pytest.raises(InvalidInput, match="three points"):
        learn(few, Learner("square"))
    same = make_classes(Mix(kind="own", added=((0, 0, 1), (0, 0, 0))))
    with pytest.raises(InvalidInput, match="guessing"):
        learn(same, Learner("ada"))
    line = make_classes(Mix(kind="own", added=tuple((v / 4, 0, v % 2) for v in range(8))))
    assert np.isfinite(learn(line, Learner("square"))["frames"][-1]["train"])


def test_the_requests():
    client = create_app().test_client()
    choices = client.get("/border_choices").get_json()
    assert [m["name"] for m in choices["method"]] == list(METHODS)
    body = {"kind": "moons", "rows": 60, "method": "forest", "trees": 5}
    assert client.post("/learn_border", json=body).get_json()["steps"] == 5
    assert "field" in client.post("/judge_border", json=body).get_json()
    for bad in ({"added": [[0, 0, 2]]}, {"added": [[9, 0, 1]]}, {"added": 3}, {"method": "x"}):
        assert client.post("/learn_border", json=body | bad).status_code == 400
