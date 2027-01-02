"""The HTTP interface of the playground: a typed-in model with any number of weights."""

import numpy as np
from flask import Blueprint, jsonify

from api import requests as read
from core.errors import InvalidInput
from core.packing import packed
from services.equations.reference import NoReference, solve
from services.equations.set_up import set_up
from services.playground import (
    checks,
    fair_test,
    intervals,
    kinds,
    own_data,
    ready_models,
    trust,
    views,
    walks,
)
from services.playground.own_model import Formulas, OwnModel

MOST_WALKERS = 4
MOST_PLACES = 30
MOST_STEPS = 2000
SHOWN_ROWS = 600
MOST_EQUATIONS = 16
MOST_PIECES = 10
# A trial of a search trains once for each fold.
MOST_FOLDS = 10


def _plain(value) -> bool:
    """Whether it is a number that can be calculated with."""
    return isinstance(value, int | float) and abs(value) < 1e12


def _objects(body: dict, key: str, most: int) -> list[dict]:
    found = body.get(key) or []
    good = isinstance(found, list) and len(found) <= most
    if not good or not all(isinstance(one, dict) for one in found):
        raise InvalidInput(f"{key} must be a list of up to {most} objects")
    return found


def _columns(given: dict) -> tuple[tuple[str, float, float, str], ...]:
    """The names and the ranges of the columns, if somebody has chosen them."""
    return own_data.checked_columns(
        [
            (
                read.text(one, "name"),
                read.number(one, "low", -1, -1e6, 1e6),
                read.number(one, "high", 1, -1e6, 1e6),
                read.one_of(one, "kind", "even", own_data.KINDS),
            )
            for one in _objects(given, "columns", 12)
        ]
    )


def _spans(given: dict) -> tuple[tuple[str, float, float], ...]:
    return tuple((name, low, high) for name, low, high, _kind in _columns(given))


def _rule(body: dict) -> str:
    """The rule of the data. An equation can do without, if nobody knows its solution."""
    given = read.table(body, "data")
    if body.get("equations"):
        return read.optional_text(given, "formula")
    return read.text(given, "formula")


def _truth(body: dict, columns: tuple[str, ...]) -> list | None:
    """The steps of the rule, for the page to draw it."""
    given = read.table(body, "data")
    if given.get("kind") == "table" or not read.optional_text(given, "formula"):
        return None
    return own_data.rule_of(_rule(body), columns).steps


def _data(body: dict, known=None) -> tuple[own_data.Rows, own_data.Rows]:
    """The rows to learn from and new ones, with the columns that were made from the others."""
    seen, _valid, new = _parts(body, known)
    return seen, new


def _parts(body: dict, known=None) -> tuple[own_data.Rows, own_data.Rows | None, own_data.Rows]:
    """The same with the validation rows between them, if somebody has asked for some."""
    seen, valid, new = _given_parts(body, known)
    for one in _objects(read.table(body, "data"), "added", 1):
        read.one_of(one, "kind", "groups", ("groups",))
        count, before = read.whole_number(one, "count", 3, 2, 12), seen
        seen, new = views.with_groups(before, new, count)
        if valid:
            _seen, valid = views.with_groups(before, valid, count)
    return seen, valid, new


def _given(body: dict, known=None) -> tuple[own_data.Rows, own_data.Rows]:
    """The rows to learn from and new ones with nothing but the columns of the table itself."""
    seen, _valid, new = _given_parts(body, known)
    return seen, new


def _given_parts(body: dict, known=None):
    given = read.table(body, "data")
    # Without a loss an equation is asked at places, not learned from rows, so nothing validates it.
    alone = body.get("equations") and not read.optional_text(body, "loss")
    share = 0 if alone else read.number(given, "validation", 0, 0, 0.5)
    seed = read.whole_number(given, "seed", 0, 0, 2**31 - 2)
    if read.one_of(given, "kind", "made", ("made", "table")) == "table":
        return own_data.parts_of_table(
            read.text(given, "content"),
            read.text(given, "target"),
            read.flag(given, "scaled", True),
            read.number(given, "share", 0.2, 0.05, 0.5),
            share,
            seed,
        )
    made, new = own_data.make(
        _rule(body),
        read.whole_number(given, "features", 1, 1, 12),
        read.whole_number(given, "rows", 200, 10, own_data.MOST_ROWS),
        read.number(given, "noise", 0.2, 0, 10),
        read.number(given, "outliers", 0, 0, 0.5),
        read.number(given, "reach", 3, 0.1, 100),
        seed,
        own_data.Shape(
            read.one_of(given, "noise_kind", "normal", own_data.NOISES),
            read.number(given, "growth", 0, 0, 1),
            read.one_of(given, "spacing", "uniform", own_data.SPACINGS),
            read.number(given, "gap", 0, 0, 0.9),
            read.number(given, "related", 0, 0, 0.99),
            _columns(given),
        ),
        known,
    )
    return *own_data.with_validation(made, share, seed), new


def _reference(body: dict, model: OwnModel) -> tuple:
    """The calculated solution of the equations, or why there is none."""
    given = read.table(body, "data")
    if not body.get("equations") or given.get("kind") == "table" or _rule(body):
        return None, None
    if not model.formulas.shown:
        return None, "the last line of the model is no name of an unknown function"
    texts = [read.text(one, "text") for one in _objects(body, "equations", MOST_EQUATIONS)]
    try:
        # The numbers the data are made with, even if the network has to find them.
        real = read.table(body, "constants")
        real = {name: read.number(real, name, 1, -1e6, 1e6) for name in real}
        names = set(model.formulas.weights)
        real = {name: value for name, value in real.items() if name in names - {*model.fixed}}
        found = solve(texts, model.formulas.unknowns, _spans(given), model.fixed | real)
    except NoReference as error:
        return None, str(error)
    return found[model.formulas.shown], None


def _formulas(body: dict, columns: tuple[str, ...]) -> Formulas:
    penalties = (read.number(body, name, 0, 0, 100) for name in ("l1", "l2"))
    equations = tuple(
        (read.text(one, "text"), read.number(one, "weight", 1, 0, 1e6))
        for one in _objects(body, "equations", MOST_EQUATIONS)
    )
    loss = read.optional_text(body, "loss")
    return Formulas(read.text(body, "formula"), loss, columns, *penalties, equations)


def _model(body: dict, columns: tuple[str, ...]) -> tuple[OwnModel, np.ndarray]:
    """The model, and where the learned weights begin."""
    formulas = _formulas(body, columns)
    values = read.table(body, "weights")
    first = {name: read.number(values, name, 1.0, -1e6, 1e6) for name in formulas.weights}
    still = body.get("fixed") or []
    if not isinstance(still, list):
        raise InvalidInput("fixed must be a list of names")
    learned = tuple(name for name in formulas.weights if name not in still)
    if not learned:
        raise InvalidInput("At least one weight has to be trained")
    fixed = {name: value for name, value in first.items() if name not in learned}
    clip = read.number(body, "clip", 0, 0, 1e6)
    return OwnModel(formulas, learned, fixed, clip), np.array([first[name] for name in learned])


def _growing(body: dict, model: OwnModel) -> tuple[str | None, walks.Growing | None]:
    """The variable in which the range can grow, and how it does if somebody wants it to."""
    pieces = read.whole_number(body, "pieces", 1, 1, MOST_PIECES)
    spans = _spans(read.table(body, "data"))
    by = model.formulas.begins(spans)
    if not by or pieces == 1:
        return by, None
    low, high = next((low, high) for name, low, high in spans if name == by)
    return by, walks.Growing(by, low, high, pieces)


def _axes(body: dict, learned: tuple[str, ...]) -> tuple[int, int] | None:
    """The two weights that the surface shows. One weight alone has none."""
    if len(learned) < 2:
        return None
    names = body.get("axes")
    chosen = [n for n in names if n in learned] if isinstance(names, list) else []
    chosen = list(dict.fromkeys([*chosen, *learned]))[:2]
    return learned.index(chosen[0]), learned.index(chosen[1])


def _all_rows(body: dict) -> own_data.Rows:
    """The rows to choose a model with: those for training and validation, never the test rows."""
    return _chosen_and_held(body)[0]


def _chosen_and_held(body: dict) -> tuple[own_data.Rows, own_data.Rows]:
    """The rows to choose a model with, and those for the test at the end. None has a scale yet."""
    given = read.table(body, "data")
    if given.get("kind") != "table":
        seen, new = _data(body | {"data": given | {"validation": 0}})
        return seen, new
    rows = fair_test.whole_table(read.text(given, "content"), read.text(given, "target"))
    share = read.number(given, "share", 0.2, 0.05, 0.5)
    seed = read.whole_number(given, "seed", 0, 0, 2**31 - 2)
    held, rest = own_data.held_back(rows.size, share, seed)
    # In the order of the table, for a split that goes on in time.
    return rows.take(np.sort(rest)), rows.take(np.sort(held))


def _test(body: dict) -> fair_test.Test:
    given, data = read.table(body, "test"), read.table(body, "data")
    return fair_test.Test(
        read.whole_number(given, "folds", 5, 2, 10),
        read.whole_number(given, "rounds", 4, 1, 20),
        read.one_of(given, "hold", "random", fair_test.HOLDS),
        read.whole_number(given, "seed", 0, 0, 2**31 - 2),
        read.whole_number(given, "starts", 1, 1, 10),
        read.number(body, "spread", 2, 0.1, 10),
        read.flag(given, "tuned", True),
        # What a rule makes is learned from as it is, as while building.
        data.get("kind") == "table" and read.flag(data, "scaled", True),
    )


def _learning(body: dict, rows: own_data.Rows | None = None) -> tuple:
    """Rows, test, splits and model, and how the model learns: algorithm, start, steps, batch."""
    given, test = rows, _test(body)
    rows = given or _all_rows(body)
    model, start = _model(body, tuple(rows.columns))
    first = _objects(body, "walkers", MOST_WALKERS)[:1]
    if not first:
        raise InvalidInput("walkers must begin with the algorithm that learns the model")
    kind = walks.usable_kind(read.text(first[0], "algorithm"), model)
    settings = read.table(first[0], "settings")
    steps = read.whole_number(body, "steps", 300, 1, MOST_STEPS)
    batch = read.whole_number(body, "batch", 0, 0, own_data.MOST_ROWS) * walks.in_batches(kind)
    work = steps * test.starts * (rows.size + walks.EXTRA) * model.formulas.work
    if work > walks.MOST_WORK:
        raise InvalidInput("This is too much work: use fewer steps, starts or rows")
    # Whoever brings the rows also splits them.
    cuts = [] if given else fair_test.splits(rows.y, test)
    return rows, test, cuts, model, (lambda: kind(settings), start, steps, batch)


def _shown(rows: own_data.Rows) -> dict:
    some = rows.take(slice(0, SHOWN_ROWS))
    return {
        "columns": {n: x.tolist() for n, x in some.columns.items()},
        "y": some.y.tolist(),
        "places": None if some.places is None else some.places.tolist(),
    }


def create_playground_api() -> Blueprint:
    api = Blueprint("playground", __name__)

    @api.post("/read_table")
    def read_table():
        """The columns of a table that can be used, and what they are called in a formula."""
        columns = own_data.read_table(read.text(read.json_body(), "content"))
        return jsonify(
            {
                "columns": [{"name": name, "label": label} for name, label, _values in columns],
                "rows": len(columns[0][2]),
            }
        )

    @api.post("/set_up_equation")
    def set_up_equation():
        """A network, its conditions and its columns for a differential equation somebody typed."""
        body = read.json_body()
        return jsonify(
            set_up(
                read.text(body, "text"),
                _spans(body),
                read.whole_number(body, "neurons", 8, 1, 40),
                read.whole_number(body, "layers", 1, 1, 2),
                read.flag(body, "table", False),
            )
        )

    @api.post("/read_model")
    def read_model():
        """How a typed-in model is understood: its weights, its columns, and what is odd."""
        body = read.json_body()
        columns = body.get("columns") or []
        if not isinstance(columns, list) or not all(isinstance(n, str) for n in columns):
            raise InvalidInput("columns must be a list of names")
        return jsonify(_formulas(body, tuple(columns)).explain())

    @api.post("/check_equation")
    def check_equation():
        """Trains more networks for the same equations, to see whether they say the same.

        It takes what `run_playground` does, and as `found` the weights that are to be checked.
        """
        body = read.json_body()
        seen, new = _data(body)
        model, start = _model(body, tuple(seen.columns))
        if not model.formulas.equations:
            raise InvalidInput("Only a network that solves equations can be checked")
        if model.formulas.uses_y and (known := _reference(body, model)[0]):
            seen, new = _data(body, known)
        given = read.table(body, "found")
        found = np.array([read.number(given, n, 0, -1e13, 1e13) for n in model.learned])
        first = _objects(body, "walkers", MOST_WALKERS)[:1]
        if not first:
            raise InvalidInput("walkers must begin with the algorithm to check")
        kind = walks.usable_kind(read.text(first[0], "algorithm"), model)
        settings = read.table(first[0], "settings")
        steps = read.whole_number(body, "steps", 300, 1, MOST_STEPS)
        batch = read.whole_number(body, "batch", 0, 0, own_data.MOST_ROWS)
        begins, growing = _growing(body, model)
        other = None
        if begins and not growing:
            _begins, other = _growing(body | {"pieces": trust.PIECES}, model)
        ways = [growing] * trust.SAME + [other if begins else growing] * trust.OTHER
        starts = _other_starts(body, model, start, len(ways))
        rows = batch * walks.in_batches(kind)
        checked = trust.others(
            model, seen, new, lambda: kind(settings), found, starts, steps, rows, ways
        )
        return jsonify(checked | trust.signs(model, seen, new, found) | {"begins": begins})

    def _asked(body: dict):
        """The rows, the model and the weights that somebody wants to look closer at."""
        seen, new = _data(body)
        model, start = _model(body, tuple(seen.columns))
        if not model.task:
            seen = new = own_data.NOTHING
        given = read.table(body, "at")
        at = [read.number(given, name, 0, -1e13, 1e13) for name in model.learned]
        return seen, new, model, start, np.array(at)

    def _first(body: dict, model: OwnModel) -> tuple:
        """The first algorithm, ready to begin as often as wanted, and how long it learns."""
        first = _objects(body, "walkers", MOST_WALKERS)[:1]
        if not first:
            raise InvalidInput("walkers must begin with the algorithm to check")
        kind, settings = (
            walks.usable_kind(read.text(first[0], "algorithm"), model),
            read.table(first[0], "settings"),
        )
        steps = read.whole_number(body, "steps", 300, 1, MOST_STEPS)
        batch = read.whole_number(body, "batch", 0, 0, own_data.MOST_ROWS)
        return lambda: kind(settings), steps, batch * walks.in_batches(kind)

    @api.post("/check_slope")
    def check_slope():
        """The slope the training follows, against the one measured with very small steps."""
        seen, _new, model, _start, at = _asked(read.json_body())
        return jsonify(checks.slope(model, seen, at))

    @api.post("/check_starts")
    def check_starts():
        """The same training from other first weights: whether it ends at the same answer."""
        body = read.json_body()
        seen, new, model, start, at = _asked(body)
        algorithm, steps, batch = _first(body, model)
        return jsonify(checks.starts(model, seen, new, algorithm, start, at, steps, batch))

    @api.post("/basins")
    def basins():
        """Where the training ends from some places of the plane that is drawn."""
        body = read.json_body()
        seen, _new, model, _start, at = _asked(body)
        plane, places = checks.plane_of(body.get("directions"), len(at)), body.get("places")
        good = isinstance(places, list) and 1 <= len(places) <= MOST_PLACES
        if not good or not all(
            isinstance(one, list) and len(one) == 2 and all(_plain(v) for v in one)
            for one in places
        ):
            raise InvalidInput(f"places must be up to {MOST_PLACES} pairs of numbers")
        starts = at + np.array(places, dtype=float) @ plane
        algorithm, steps, batch = _first(body, model)
        ends = checks.arrivals(model, seen, algorithm, starts, steps, batch)
        return jsonify({"ends": ends})

    @api.post("/loss_pulls")
    def loss_pulls():
        """How hard every term of the cost pulls at the weights, at some steps of a training."""
        body = read.json_body()
        seen, _new, model, _start, at = _asked(body)
        places = body.get("places")
        good = isinstance(places, list) and 1 <= len(places) <= MOST_PLACES
        if not good or not all(
            isinstance(one, list) and len(one) == len(at) and all(_plain(v) for v in one)
            for one in places
        ):
            raise InvalidInput(f"places must be up to {MOST_PLACES} lists, a number per weight")
        return jsonify({"terms": checks.pulls(model, seen, np.array(places, dtype=float))})

    @api.post("/curvature")
    def curvature():
        """How the cost bends at one place: in all weights, and in the plane that is drawn."""
        body = read.json_body()
        seen, _new, model, _start, at = _asked(body)
        return jsonify(checks.bend(model, seen, at, body.get("directions")))

    @api.post("/weight_effects")
    def weight_effects():
        """What each weight does to the cost at one place, all others held."""
        seen, _new, model, _start, at = _asked(read.json_body())
        return jsonify(checks.effects(model, seen, at))

    @api.post("/begin_test")
    def begin_test():
        """What a test has to do: its rows, its splits, and the ready models that fit the data."""
        body = read.json_body()
        rows, test = _all_rows(body), _test(body)
        model, _start = _model(body, tuple(rows.columns))
        if not model.formulas.uses_y or not model.formulas.fits:
            raise InvalidInput("Only a model that learns y from data can be tested")
        classes, columns = fair_test.two_classes(rows.y), len(rows.columns)
        cuts = fair_test.splits(rows.y, test)
        return jsonify(
            {
                "rows": rows.size,
                "columns": {n: x.tolist() for n, x in rows.columns.items()},
                "y": rows.y.tolist(),
                "classes": classes,
                "splits": len(cuts),
                "seen": len(cuts[0][0]),
                "twice": fair_test.twice(rows),
                "weights": len(model.learned),
                "ready": [
                    {"name": name, "label": ready_models.label_of(name, classes)}
                    for name in ready_models.READY
                    if ready_models.fitting(name, columns, classes)
                ],
            }
        )

    @api.post("/test_split")
    def test_split():
        """All models on one split of the test. The page asks for one after the other."""
        body = read.json_body()
        rows, test, cuts, model, learning = _learning(body)
        split = read.whole_number(body, "split", 0, 0, len(cuts) - 1)
        names = body.get("rivals")
        if not isinstance(names, list) or not all(n in ready_models.READY for n in names):
            raise InvalidInput(f"rivals must be a list of {', '.join(ready_models.READY)}")
        cut = cuts[split]
        told = [
            fair_test.timed(fair_test.own, model, *learning, rows, cut, split, test),
            *(fair_test.timed(fair_test.ready, name, rows, cut, split, test) for name in names),
        ]
        return jsonify({"models": told, "seen": len(cut[0]), "unseen": cut[1].tolist()})

    @api.post("/search_trial")
    def search_trial():
        """One set of hyperparameters, measured on every fold. The test rows take no part."""
        rows, test, cuts, model, learning = _learning(read.json_body())
        if len(cuts) > MOST_FOLDS:
            raise InvalidInput(f"A trial is measured on at most {MOST_FOLDS} folds")
        ends = [fair_test.own(model, *learning, rows, cut, k, test) for k, cut in enumerate(cuts)]
        return jsonify(
            {
                "errors": [one["error"] for one in ends],
                "moving": sum(one.get("moving", False) for one in ends),
                "rows": rows.size,
                "classes": fair_test.two_classes(rows.y),
            }
        )

    @api.post("/interval")
    def interval():
        """How sure the model is: an interval around it, or how often its chances come true.

        It learns from the training rows alone. The validation rows say whether it keeps its word.
        """
        body = read.json_body()
        seen, valid, new = _given_parts(body)
        _rows, _test, _cuts, model, learning = _learning(body | {"test": {}}, seen)
        level = read.number(body, "level", 0.9, 0.5, 0.99)
        loss = read.text(body, "loss")
        if fair_test.two_classes(seen.y):
            chance = (
                (lambda p: 1 / (1 + np.exp(-p)))
                if (kinds.loss_kind(model.formulas, loss) == "logistic")
                else (lambda p: p)
            )
            return jsonify({"chances": intervals.calibration(model, learning, seen, chance)})
        if kinds.loss_kind(model.formulas, loss) == "logistic":
            raise InvalidInput("The training rows need both classes, 0 and 1")
        kind = kinds.kind_of(model, loss)
        plain = not (model.formulas.l1 or model.formulas.l2 or model.formulas.equations)
        squared = kinds.loss_kind(model.formulas, loss) == "squared"
        able = bool(kind and kind["linear"] and plain and squared)
        ways = ["cross", "exact"] if able else ["cross"]
        way = read.one_of(body, "way", "cross", ("cross", "exact"))
        if way not in ways:
            raise InvalidInput(
                "The formula needs a model that is linear in its weights, with the squared error "
                "alone as its cost"
            )
        band = (
            intervals.exact(model, seen, level)
            if way == "exact"
            else intervals.cross(model, learning, seen, level)
        )
        at = read.table(body, "held")
        held = {name: read.number(at, name, 0, -1e13, 1e13) for name in seen.columns}
        # New rows from a formula cost nothing. Those of a table are kept for the end.
        made = read.table(body, "data").get("kind") != "table"
        check = valid or (new if made else None)
        # The new rows have no outliers, whatever the training rows have.
        clean = (
            made and not valid and read.number(read.table(body, "data"), "outliers", 0, 0, 0.5) > 0
        )
        return jsonify(
            {
                "along": intervals.along(band, seen, held),
                "ways": ways,
                "holds_for": band.sure,
                "check": intervals.covered(band, check) | {"clean": clean} if check else None,
                "rows": seen.size,
            }
        )

    @api.post("/final_test")
    def final_test():
        """The chosen models on the test rows, learned from all others. To be asked once, at the
        end: whoever goes on choosing by these errors has no test rows any more."""
        body = read.json_body()
        rows, test, _cuts, model, learning = _learning(body)
        _rows, held = _chosen_and_held(body)
        names = body.get("rivals")
        if not isinstance(names, list) or not all(n in ready_models.READY for n in names):
            raise InvalidInput(f"rivals must be a list of {', '.join(ready_models.READY)}")
        whole = fair_test.beside(rows, held)
        cut = np.arange(rows.size), np.arange(rows.size, whole.size)
        told = [
            fair_test.timed(fair_test.own, model, *learning, whole, cut, 0, test),
            *(fair_test.timed(fair_test.ready, name, whole, cut, 0, test) for name in names),
        ]
        return jsonify({"models": told, "seen": rows.size, "unseen": held.size})

    @api.post("/watch_model")
    def watch_model():
        """How one model of the test learns the first split: its curve over a column, step by step.

        `watch` is "own" or a ready model, whose `values` are those it has used in the test.
        """
        body = read.json_body()
        rows, test, cuts, model, learning = _learning(body)
        column = read.one_of(body, "column", next(iter(rows.columns)), tuple(rows.columns))
        name = read.one_of(body, "watch", "own", ("own", *ready_models.READY))
        if name == "own":
            begun = read.whole_number(body, "begun", 0, 0, test.starts - 1)
            told = fair_test.watch_own(model, *learning, rows, cuts[0], column, test, begun)
        else:
            known, given = ready_models.READY[name], read.table(body, "values")
            values = known.values_for(len(rows.columns))
            if given and given not in values:
                raise InvalidInput(f"{known.label} was not tested with these values")
            told = fair_test.watch_ready(name, given or values[0], rows, cuts[0], column, 0)
        if not told["frames"]:
            raise InvalidInput("This model has no answer that is a number")
        line = fair_test.across(rows, column).columns[column]
        return jsonify(told | {"places": line.tolist(), "column": column})

    @api.post("/judge_test")
    def judge_test():
        """The means of a test, and which differences are more than luck."""
        body = read.json_body()
        errors = body.get("errors")
        good = isinstance(errors, list) and 1 <= len(errors) <= 1 + len(ready_models.READY)
        if not good or not all(isinstance(one, list) and one for one in errors):
            raise InvalidInput("errors must hold a list of numbers for every model")
        if len({len(one) for one in errors}) > 1 or len(errors[0]) > fair_test.MOST_SPLITS:
            raise InvalidInput("Every model needs an error for the same splits")
        errors = [
            [None if e is None else read.number({"error": e}, "error", 0, 0, 1e300) for e in one]
            for one in errors
        ]
        share = read.number(body, "share", 0.25, 1e-6, 1e6)
        return jsonify({"models": fair_test.judge(errors, share)})

    @api.post("/map_rows")
    def map_rows():
        """The rows to learn from as places on a plane, near each other where they are alike."""
        body = read.json_body()
        seen, _new = _given(body)
        return jsonify(
            views.map_rows(
                seen,
                read.one_of(body, "kind", "pca", views.MAPS),
                read.whole_number(body, "neighbours", views.NEIGHBOURS, 2, 100),
                read.number(body, "least", views.LEAST, 0, 1),
            )
        )

    @api.post("/run_playground")
    def run_playground():
        """Up to four algorithms on the same model: every weight after every step."""
        body = read.json_body()
        seen, valid, new = _parts(body)
        names = tuple(seen.columns)
        model, start = _model(body, names)
        reference, why = _reference(body, model)
        if reference:
            seen, new = _data(body, reference)
        truth = _truth(body, names) if model.task else None
        if not model.task:
            seen, valid, new = own_data.NOTHING, None, own_data.NOTHING
        walkers = body.get("walkers")
        if not isinstance(walkers, list) or not 1 <= len(walkers) <= MOST_WALKERS:
            raise InvalidInput(f"walkers must be a list of 1 to {MOST_WALKERS} algorithms")
        if not all(isinstance(one, dict) for one in walkers):
            raise InvalidInput("Every walker must be an object")
        chosen = [(read.text(one, "algorithm"), read.table(one, "settings")) for one in walkers]
        steps = read.whole_number(body, "steps", 300, 1, MOST_STEPS)
        batch = read.whole_number(body, "batch", 0, 0, own_data.MOST_ROWS)
        begins, growing = _growing(body, model)
        patience = read.whole_number(body, "patience", 0, 0, MOST_STEPS)
        found = walks.run(
            model, seen, new, chosen, start, steps, batch, growing, valid=valid, patience=patience
        )
        before, turn = [], read.table(body, "turn")
        if turn:
            # The walks as they would have gone on stay in the answer, to compare with.
            values = read.table(turn, "weights")
            later = [
                (read.text(one, "algorithm"), read.table(one, "settings"))
                for one in _objects(turn, "walkers", MOST_WALKERS)
            ]
            if len(later) != len(chosen):
                raise InvalidInput("turn needs as many walkers as there are")
            before, found = (
                found,
                walks.run(
                    model,
                    seen,
                    new,
                    chosen,
                    start,
                    steps,
                    batch,
                    growing,
                    later,
                    read.whole_number(turn, "step", 0, 0, steps),
                    {
                        k: read.number(values, name, 0, -1e13, 1e13)
                        for k, name in enumerate(model.learned)
                        if name in values
                    },
                    valid,
                    patience,
                ),
            )
        axes, paths = _axes(body, model.learned), [one["path"] for one in found]
        # A walk that has run away ends far from everything worth a picture.
        calm = next((k for k, one in enumerate(found) if one["stop"] != "diverged"), None)
        middle = start if calm is None else paths[calm][-1]
        through = _through(body, model.learned, middle)
        # If all of them ran away, the first step alone says how wide the picture is.
        near = [one["path"] for one in found if one["stop"] != "diverged"] or [paths[0][:2]]
        # Two weights are a plane already. More of them have one in which most of the way lies.
        whole = read.one_of(body, "ground", "weights", ("weights", "way", "none"))
        if whole == "none":
            surface = axes = None
        elif whole == "way" and len(model.learned) > 2 and calm is not None:
            old = [one["path"] for one in before if one["stop"] != "diverged"]
            surface, axes = views.along_the_way(model, seen, near + old, paths[calm][-1]), None
            surface["whose"] = [
                [old, k]
                for old, walks_ in ((False, found), (True, before))
                for k, one in enumerate(walks_)
                if one["stop"] != "diverged"
            ]
        else:
            surface = walks.cut(model, seen, through, axes, near) if axes else None
        if surface and "directions" in surface:
            ways, home = np.array(surface["directions"]).T, paths[calm][-1]

            def onto(w):
                return (w - home) @ ways
        elif surface:

            def onto(w):
                return w[:, list(axes)]
        else:
            onto = None
        ends = [walks.goodness(model, new, path[-1]) for path in paths]
        solves = bool(model.formulas.equations)
        signs = [trust.signs(model, seen, new, path[-1]) if solves else None for path in paths]
        explained = model.formulas.explain()
        kind = kinds.kind_of(model, read.optional_text(body, "loss"))
        return jsonify(
            {
                "learned": list(model.learned),
                "fixed": model.fixed,
                "reading": explained,
                "kind": kind,
                "exact": kinds.exact(model, seen),
                "same": ["linear"] * kinds.same_as_linear(model, kind, tuple(seen.columns)),
                "inside": model.formulas.inside(),
                "begins": begins,
                "grown": growing.ends(steps) if growing else None,
                "runs": [
                    one | {"good": g, "trust": s}
                    for one, g, s in zip(walks.told(found, onto), ends, signs, strict=True)
                ],
                "before": [{"path": packed(one["path"]), "cost": one["cost"]} for one in before],
                "rows": seen.size,
                "seen": _shown(seen) if model.task else None,
                "new": _shown(new) if model.task else None,
                **({"valid": _shown(valid), "valid_rows": valid.size} if valid else {}),
                "truth": reference.told() if reference else truth,
                "no_truth": why,
                "surface": surface,
                "axes": [model.learned[k] for k in axes] if axes else None,
                "calm": calm,
                "through": dict(zip(model.learned, through.tolist(), strict=True)),
            }
        )

    return api


def _other_starts(body: dict, model: OwnModel, start: np.ndarray, count: int) -> list[np.ndarray]:
    """First weights as the equation gives them with other seeds."""
    law, spans = read.table(body, "law"), _spans(read.table(body, "data"))
    found = []
    for seed in range(1, count + 1):
        made = {}
        if read.optional_text(law, "text"):
            made = set_up(
                read.text(law, "text"),
                spans,
                read.whole_number(law, "neurons", 8, 1, 40),
                read.whole_number(law, "layers", 1, 1, 2),
                read.table(body, "data").get("kind") == "table",
                seed,
            )["weights"]
        found.append(trust.other_start(start, model.learned, made, seed))
    return found


def _through(body: dict, learned: tuple[str, ...], end: np.ndarray) -> np.ndarray:
    """Where the surface is cut: at the end of a walk, or where the page says."""
    given = read.table(body, "through")
    return np.array(
        [
            read.number(given, name, float(value), -1e13, 1e13)
            for name, value in zip(learned, end, strict=True)
        ]
    )
