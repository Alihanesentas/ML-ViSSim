"""The small transformer: right slopes, honest tests, and heads that do what they are said to do."""

from base64 import b64decode
from itertools import product

import numpy as np
import pytest

from core.errors import InvalidInput
from models.transformer import SMALLEST, Shape, Transformer
from services.attention.attention_jobs import Job
from services.attention.attention_service import Course, Plan, moments_of, rate_at
from services.data.sequence_tasks import TASKS, Brackets, Lessons, Repeat, Reverse, Sort, Text

STORY = "The lamp turns and the light runs over the water, then the ship comes home. " * 8


def trained(**given):
    course = Course(Plan(**given))
    wanted = moments_of(course.plan.steps)
    kept = [numbers for step, (_loss, numbers) in enumerate(course.train()) if step in wanted]
    return course, kept


@pytest.mark.parametrize(("network", "positions"), [*product((True, False), repeat=2)])
def test_every_slope_agrees_with_the_measured_one(network, positions):
    task = Repeat(4, 5)
    net = Transformer(Shape(5, task.places, 2, 3, 7, network, positions))
    numbers = np.random.default_rng(2).normal(size=net.count) * 0.5
    batch = task.make(np.random.default_rng(1), 3)
    loss, slope = net.slope(numbers, batch.tokens, batch.asked)
    assert loss == net.loss(numbers, batch.tokens, batch.asked)
    step = 1e-6
    for k in range(net.count):
        there, back = numbers.copy(), numbers.copy()
        there[k] += step
        back[k] -= step
        rise = net.loss(there, batch.tokens, batch.asked)
        rise -= net.loss(back, batch.tokens, batch.asked)
        assert slope[k] == pytest.approx(rise / (2 * step), abs=2e-8), k


def by_hand(net, numbers, tokens):
    """The same transformer once more, place by place and head by head, from its formula."""
    table, shape = net.parts(numbers), net.shape

    def even(row, name):
        plain = (row - row.mean()) / np.sqrt(row.var() + SMALLEST)
        return plain * table[name][0] + table[name][1]

    x = [table["symbols"][t] + table["places"][i] for i, t in enumerate(tokens)]
    attention = np.zeros((shape.layers, shape.heads, len(tokens), len(tokens)))
    size = shape.head_width
    for k in range(shape.layers):
        rows = [even(row, f"even {k}") for row in x]
        asked = [(row @ table[f"ask {k}"]).reshape(3, shape.heads, size) for row in rows]
        for i in range(len(tokens)):
            told = []
            for h in range(shape.heads):
                fit = [asked[i][0, h] @ asked[j][1, h] / np.sqrt(size) for j in range(i + 1)]
                weights = np.exp(fit) / np.exp(fit).sum()
                attention[k, h, i, : i + 1] = weights
                told.append(sum(w * asked[j][2, h] for j, w in enumerate(weights)))
            x[i] = x[i] + np.concatenate(told) @ table[f"tell {k}"]
        for i in range(len(tokens)):
            into, out = table[f"in {k}"], table[f"out {k}"]
            inner = np.maximum(even(x[i], f"even network {k}") @ into[:-1] + into[-1], 0)
            x[i] = x[i] + inner @ out[:-1] + out[-1]
    return np.array([even(row, "even end") @ table["read"] for row in x]), attention


def test_the_fast_way_gives_what_the_formula_gives():
    net = Transformer(Shape(6, 7, 2, 3, 8))
    numbers = net.begin(np.random.default_rng(5))
    tokens = np.random.default_rng(6).integers(6, size=(2, 7))
    reading = net.read(numbers, tokens)
    for row in range(2):
        logits, attention = by_hand(net, numbers, tokens[row])
        assert reading.logits[row] == pytest.approx(logits, abs=1e-12)
        assert np.stack([a[row] for a in reading.attention]) == pytest.approx(attention, abs=1e-13)


def test_nobody_looks_ahead():
    net = Transformer(Shape(6, 8, 3, 2, 12))
    numbers = net.begin(np.random.default_rng(0))
    tokens = np.random.default_rng(1).integers(6, size=(1, 8))
    other = tokens.copy()
    other[0, 5:] = (other[0, 5:] + 1) % 6
    one, two = net.read(numbers, tokens), net.read(numbers, other)
    assert one.logits[:, :5] == pytest.approx(two.logits[:, :5], abs=1e-13)
    assert not np.allclose(one.logits[:, 5:], two.logits[:, 5:])
    for weights in one.attention:
        assert np.triu(weights[0, 0], 1).max() == 0
        assert weights.sum(axis=-1) == pytest.approx(1)


def test_a_head_that_is_off_says_nothing():
    net = Transformer(Shape(5, 6, 1, 2, 8))
    numbers = net.begin(np.random.default_rng(0))
    tokens = np.random.default_rng(1).integers(5, size=(1, 6))
    without = net.read(numbers, tokens, [[1, 0]]).logits
    silent = numbers.copy()
    net.parts(silent)["tell 0"][net.shape.head_width :] = 0
    assert without == pytest.approx(net.read(silent, tokens).logits, abs=1e-13)


def test_the_first_steps_of_adam_by_hand():
    course = Course(Plan(length=4, symbols=4, steps=40, width=8))
    kept = [numbers for _, (_loss, numbers) in zip(range(3), course.train(), strict=False)]
    rng = np.random.default_rng(0)
    w = course.net.begin(rng).astype(np.float32)
    assert (kept[0] == w).all()
    speed = size = 0
    for step in (1, 2):
        batch = course.lessons.draw(rng, 64)
        slope = course.net.slope(w.astype(float), batch.tokens, batch.asked)[1]
        speed = 0.9 * speed + 0.1 * slope
        size = 0.999 * size + 0.001 * slope**2
        rate = 0.003 * step / 2 * (0.5 + 0.5 * np.cos(np.pi * (step - 1) / 40))
        assert rate_at(course.plan, step) == pytest.approx(rate, rel=1e-6)
        w = w - rate * speed / (1 - 0.9**step) / (np.sqrt(size / (1 - 0.999**step)) + 1e-8)
        assert kept[step] == pytest.approx(w, abs=2e-6)


def words(task, tokens):
    return "".join(task.alphabet[k] for k in tokens)


@pytest.mark.parametrize(
    ("task", "given", "answer"),
    [
        (TASKS["copy"](4, 5), "a b, d a", "abda"),
        (Reverse(4, 5), "abda", "adba"),
        (Sort(5, 10), "90331", "01339"),
        (Repeat(6, 8), "cafbdec", "afb"),
        (Repeat(6, 8), "cafbdef", "bde"),
        (Brackets(6), "(()(((", "4"),
        (Brackets(6), "()(())", "0"),
    ],
)
def test_the_right_answers(task, given, answer):
    tokens, right = task.read(given)
    assert words(task, right) == answer
    whole = task.batch(np.array([task.spell(given)])).tokens[0]
    assert whole.tolist() == [*tokens, *right] and len(whole) == task.places + 1


@pytest.mark.parametrize(
    ("task", "given"),
    [
        (Reverse(4, 5), "abc"),
        (Reverse(4, 5), "abcz"),
        (Repeat(6, 8), "aafbdec"),
        (Repeat(6, 8), "cafbdeg"),
        (Repeat(6, 8), "cafbdee"),
        (Brackets(6), "())((("),
    ],
)
def test_a_sequence_that_does_not_fit_is_refused(task, given):
    with pytest.raises(InvalidInput):
        task.read(given)


@pytest.mark.parametrize("task", [Reverse(3, 3), Repeat(4, 4), Brackets(6), Sort(8, 10)])
def test_what_is_tested_was_never_learned(task):
    lessons = Lessons(task, 0)
    tests = {tuple(row) for row in lessons.kept_back.tokens}
    assert len(tests) == len(lessons.kept_back.tokens) == min(400, task.different // 5)
    seen = {tuple(row) for row in lessons.draw(np.random.default_rng(0), 5000).tokens}
    assert not tests & seen
    if task.different < 200:
        assert len(tests) + len(seen) == task.different


def test_the_end_of_a_text_is_kept_back():
    text = Text(10, STORY)
    assert text.kept_back.tokens.shape[1] == 11
    joined = words(text, np.concatenate([row[:-1] for row in text.kept_back.tokens]))
    clean = " ".join(STORY.split())
    start = len(clean) - len(clean) // 5
    assert clean[start:].startswith(joined)
    assert len(text._seen) == start
    with pytest.raises(InvalidInput):
        text.read("Quark")


def test_two_layers_make_an_induction_head_and_one_does_not():
    plan = {"task": "repeat", "length": 10, "symbols": 12, "steps": 600}
    course, kept = trained(**plan, layers=2)
    assert course.exam(kept[-1])["answers"] > 0.98
    second = course.heads(kept[-1])[1]
    best = max(second, key=lambda head: head["answer"])
    # It looks at the symbol that has to come next, and without it nothing works.
    assert best["answer"] > 0.8 and best["without"]["answers"] < 0.1
    alone, kept = trained(**plan, layers=1)
    assert alone.exam(kept[-1])["answers"] < 0.4


def test_order_needs_positions():
    course, kept = trained(positions=False)
    assert course.exam(kept[-1])["answers"] < 0.1
    course, kept = trained(steps=300)
    assert course.exam(kept[-1])["answers"] > 0.98


def test_reading_out_agrees_with_counting():
    course, kept = trained(task="sort", length=5, symbols=6, steps=60, layers=2)
    exam, tests = course.exam(kept[-1]), course.lessons.kept_back.tokens
    right, chance = [], []
    for row in tests:
        result = course.write(kept[-1], row[:6])
        right.append(result["written"] == row[6:].tolist())
        if right[-1]:
            chance.append(result["chances"][range(5, 10), row[6:]])
        assert result["chances"][5:].argmax(axis=1).tolist() == result["written"]
        assert result["chances"].shape == (10, 7)
    assert exam["answers"] == np.mean(right) and 0 < exam["answers"] < 1
    assert result["attention"].shape == (2, 2, 10, 10)
    assert result["attention"].sum(axis=-1) == pytest.approx(1)


def test_the_map_shows_real_distances():
    course, kept = trained(length=5, symbols=2, steps=30, width=2, heads=1)
    result = course.map_of_symbols(kept)
    table = course.net.parts(kept[-1])["symbols"]
    points = np.array(result["symbols"]["points"][-1])
    # Two directions hold everything there is, so all distances stay as they are.
    assert result["symbols"]["explained"][-1] == pytest.approx(1)
    for a, b in ((0, 1), (0, 2), (1, 2)):
        real = np.linalg.norm(table[a] - table[b])
        assert np.linalg.norm(points[a] - points[b]) == pytest.approx(real, rel=1e-5)
    wide = trained(length=4, symbols=8, steps=30)
    shares = wide[0].map_of_symbols(wide[1])["places"]["explained"]
    assert all(0 < share < 1 for share in shares)


def test_the_moments_of_a_training():
    for steps in (10, 600, 5000):
        moments = moments_of(steps)
        assert moments[0] == 0 and moments[-1] == steps and len(moments) <= 40
        assert moments == sorted(set(moments))


def finished(post, job):
    """Asks for more until the training is over, as the page does."""
    loss = []
    while job["state"] == "running":
        before = job["step"], len(job["moments"])
        job = post("/continue_attention", id=job["id"], since=len(loss))
        assert (job["step"], len(job["moments"])) != before
        loss += job["loss"]
    return job | {"loss": loss}


def test_over_http(client, post):
    plan = {"length": 4, "symbols": 5, "steps": 60, "layers": 2, "width": 16}
    job = finished(post, post("/train_attention", **plan))
    assert job["state"] == "done" and len(job["loss"]) == 60
    assert post("/train_attention", **plan)["state"] == "done"
    assert post("/train_attention", **plan, text="unused")["id"] == job["id"]
    reading = post("/read_attention", id=job["id"], sequence="abca")
    assert reading["right"] == [0, 2, 1, 0] and len(reading["frames"]) == len(job["moments"])
    end = reading["frames"][-1]
    assert end["exam"] == job["moments"][-1]
    attention = np.frombuffer(b64decode(end["attention"]), "<f4").reshape(2, 2, 8, 8)
    assert attention.sum(axis=-1) == pytest.approx(1, abs=1e-6)
    off = post("/read_attention", id=job["id"], sequence="abca", off=[[1, 0]], since=5)
    assert len(off["frames"]) == len(job["moments"]) - 5
    heads = post("/heads_attention", id=job["id"], moment=len(job["moments"]) - 1)["heads"]
    assert heads[1][0]["without"] == {
        k: off["frames"][-1]["exam"][k] for k in heads[1][0]["without"]
    }
    maps = post("/symbols_attention", id=job["id"])
    assert len(maps["symbols"]["points"][0]) == 6 and len(maps["places"]["points"][0]) == 8


def test_the_same_plan_gives_the_same_numbers():
    one, two = (trained(length=4, symbols=4, steps=20)[1][-1] for _ in range(2))
    assert (one == two).all()


def test_how_it_is_cut_changes_nothing():
    plan = Plan(length=4, symbols=4, steps=30, seed=7)
    whole, pieces = Job(Course(plan)), Job(Course(plan))
    whole.go_on(1000)
    assert whole.state == "done" and len(whole.losses) == 30
    while pieces.state == "running":
        before = len(pieces.losses)
        pieces.go_on(-1)
        assert len(pieces.losses) - before <= 1
    assert pieces.describe() == whole.describe()
    assert all((a == b).all() for a, b in zip(pieces.networks, whole.networks, strict=True))


def test_it_needs_no_threads(post, monkeypatch):
    def refuse(_thread):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr("threading.Thread.start", refuse)
    job = finished(post, post("/train_attention", length=4, symbols=4, steps=25, seed=5))
    assert job["state"] == "done" and len(job["loss"]) == 25
    assert job["moments"][-1]["step"] == 25


def test_a_stopped_training_can_be_used_and_goes_on_later(post):
    plan = {"length": 12, "layers": 3, "steps": 2000}
    job = post("/train_attention", **plan)
    job = post("/continue_attention", id=job["id"])
    assert job["state"] == "running" and job["moments"][0]["step"] == 0
    assert post("/read_attention", id=job["id"], sequence="abcdefghabcd")["frames"]
    assert post("/train_attention", **plan)["step"] == job["step"]


def test_numbers_that_become_too_large_end_the_training():
    course = Course(Plan(length=4, symbols=4, steps=20))
    first = next(course.train())
    course.train = lambda: iter([first])
    job = Job(course)
    job.go_on(1000)
    assert job.state == "diverged" and len(job.moments) == 1


@pytest.mark.parametrize(
    "wrong",
    [
        {"task": "poem"},
        {"length": 2},
        {"length": 13},
        {"task": "sort", "symbols": 11},
        {"task": "repeat", "length": 8, "symbols": 7},
        {"task": "brackets", "length": 5},
        {"task": "text", "text": "short"},
        {"heads": 5},
        {"positions": "yes"},
        {"rate": 0},
        {"layers": 4, "heads": 4, "width": 64, "network": True, "steps": 10_000, "length": 12},
    ],
)
def test_wrong_settings_are_refused(client, wrong):
    answer = client.post("/train_attention", json=wrong)
    assert answer.status_code == 400 and answer.get_json()["error"]


def test_wrong_questions_are_refused(client, post):
    job = finished(post, post("/train_attention", length=4, symbols=4, steps=10))
    for path, body in (
        ("read", {"sequence": "abc"}),
        ("read", {"sequence": "abcd", "off": [[3, 0]]}),
        ("read", {"sequence": "abcd", "off": "all"}),
        ("heads", {"moment": 99}),
    ):
        answer = client.post(f"/{path}_attention", json={"id": job["id"], **body})
        assert answer.status_code == 400, body
    assert client.post("/continue_attention", json={"id": "nothing"}).status_code == 404
