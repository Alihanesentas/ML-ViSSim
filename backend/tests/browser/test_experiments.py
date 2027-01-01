"""The experiments of the lab, and the search for hyperparameters that is written down there."""

import json
import re

import pytest
from playwright.sync_api import expect
from test_desk import READY
from test_page import SEEN, address, browser  # noqa: F401

RUNS = "page.acts.journal.entries"


@pytest.fixture
def lab(browser, address):  # noqa: F811
    context = browser.new_context(viewport={"width": 1440, "height": 900}, accept_downloads=True)
    context.add_init_script(SEEN)
    page, problems = context.new_page(), []
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.goto(f"{address}playground.html?example=2")
    page.wait_for_function(READY, timeout=60_000)
    page.wait_for_function(f"{RUNS}.length === 1")
    yield page
    context.close()
    assert not problems


def run(page, change):
    """Changes something, and waits until the run is written down."""
    before = page.evaluate(f"{RUNS}.length")
    page.evaluate("(change) => page.acts.dropLoss(change)", change)
    page.wait_for_function(f"(n) => {RUNS}.length > n", arg=before, timeout=30_000)


def test_runs_are_kept_compared_opened_again_and_saved(lab):
    page = lab
    run(page, {"l2": 0.1})
    run(page, {"formula": "w0 + w1*x1", "l2": 0})
    page.get_by_role("tab", name="Experiments").click()
    table = page.locator("#pane-experiments")
    expect(table.locator(".run-row:not(.heads)")).to_have_count(3)
    for number in (1, 2):
        table.get_by_label(f"Select experiment {number}", exact=True).check()
    held = table.locator(".held")
    expect(held).to_contain_text("L2 0.1")
    expect(held.locator("summary")).to_contain_text("The same in all")
    assert held.locator(".curves path").count() == 4
    # Only what differs stands at the top, so the model does not.
    names = held.locator("> table tbody th").all_inner_texts()
    assert "Penalties" in names and "Training cost" in names and "Model" not in names

    first = page.evaluate(f"{RUNS}[0].runs[0].cost")
    with page.expect_download() as got:
        table.get_by_role("button", name="Report").click()
    report = got.value.path().read_text("utf-8")
    assert (
        "Experiments 1, 2" in report and "<svg" in report and "The test rows are not used" in report
    )
    with page.expect_download() as got:
        table.get_by_role("button", name="JSON").click()
    kept = json.loads(got.value.path().read_text("utf-8"))
    assert [one["id"] for one in kept["experiments"]] == [1, 2]

    # Opened again it is the same model, and it ends at the same cost.
    table.locator(".run-row", has=page.get_by_label("Select experiment 1", exact=True)).get_by_role(
        "button", name="Open"
    ).click()
    page.wait_for_function("page.state.plan.formula.includes('w3') && !page.state.plan.l2")
    page.wait_for_function("!document.body.hasAttribute('aria-busy')")
    page.wait_for_function("page.acts.journal.now === 1")
    assert page.evaluate("page.state.result.runs[0].cost.at(-1)") == pytest.approx(first, rel=1e-9)
    assert page.evaluate(f"{RUNS}.length") == 3

    # They are still there after a reload.
    page.reload()
    page.wait_for_function("window.desk?.board.model", timeout=60_000)
    assert page.evaluate(f"{RUNS}.length") == 3


def test_an_experiment_with_a_table_brings_the_table_back(lab, tmp_path):
    page = lab
    file = tmp_path / "homes.csv"
    lines = [f"{40 + 7 * k % 90},{1 + k % 4},{100 + 3 * (40 + 7 * k % 90)}" for k in range(60)]
    file.write_text("size,rooms,price\n" + "\n".join(lines))
    page.set_input_files("#file", file)
    page.wait_for_function(f"{RUNS}.length === 2", timeout=30_000)
    assert page.evaluate(f"{RUNS}[1].data.valid") > 0
    assert page.evaluate(f"{RUNS}[1].runs[0].score") > 0.9
    page.evaluate(f"page.acts.reopen({RUNS}[0])")
    page.wait_for_function("desk.board.table.own.join() === 'x1,x2,x3'")
    page.evaluate(
        f"page.acts.reopen({RUNS}[1], page.acts.journal.tables[{RUNS}[1].data.mark].sheet)"
    )
    page.wait_for_function("desk.board.table.own.join() === 'size,rooms'")


def test_a_search_beats_bad_settings_and_says_how_many_trials(lab):
    page = lab
    change = {"walkers": [{"algorithm": "GradientDescent", "settings": {"learning_rate": 0.0003}}]}
    run(page, change)
    page.evaluate("desk.layout = 'search'")
    box = page.locator("[data-screen=search]")
    box.locator("select").select_option("12")
    box.get_by_role("button", name="Run 12 trials").click()
    expect(box.locator(".said")).to_contain_text("12 of 12 trials", timeout=90_000)
    expect(box.locator(".found")).to_contain_text("Lowest")
    found = box.locator(".found b").inner_text()
    now = re.search(r"Now: ([\d.]+)", box.locator(".found").inner_text())[1]
    assert float(re.search(r"[\d.]+", found)[0]) < float(now)
    before = page.evaluate(f"{RUNS}.length")
    box.get_by_role("button", name="Use these values").click()
    page.wait_for_function(f"(n) => {RUNS}.length > n", arg=before, timeout=30_000)
    assert page.evaluate(f"{RUNS}.at(-1).searched.trials") == 12
    assert page.evaluate("page.state.plan.walkers[0].settings.learning_rate") > 0.0003
    # The trials are still right for what was not searched, until that changes as well.
    expect(box.locator(".found")).to_contain_text("Lowest")
    run(page, {"formula": page.evaluate("page.state.plan.formula"), "l1": 0.01})
    expect(box.locator(".found")).to_be_empty()
    assert "searched" not in page.evaluate(f"Object.keys({RUNS}.at(-1))")


def test_two_tabs_write_into_the_same_experiments(lab):
    other, page = lab.context.new_page(), lab
    other.goto(page.url.split("#")[0])
    other.wait_for_function(
        "window.desk?.board.model && page.acts.journal.now === 1", timeout=60_000
    )
    run(page, {"l2": 0.1})
    other.wait_for_function(f"{RUNS}.length === 2")
    run(other, {"l2": 0.2})
    page.wait_for_function(f"{RUNS}.length === 3")
    assert page.evaluate(f"{RUNS}.map(({{ id }}) => id)") == [1, 2, 3]
    # Also what the other tab has written a moment ago, before this one was told.
    told = page.evaluate(
        """() => {
            const key = "lab-experiments", all = JSON.parse(localStorage.getItem(key));
            localStorage.setItem(key, JSON.stringify([...all, { ...all[0], id: 4, sign: "new" }]));
            page.acts.journal.note(1, "first");
            return page.acts.journal.entries.map(({ id }) => id);
        }"""
    )
    assert told == [1, 2, 3, 4]
    other.close()


def test_a_note_is_no_formula_for_a_spreadsheet(lab):
    lab.evaluate("page.acts.journal.note(1, '=1+1')")
    table = lab.evaluate(f"async () => (await import('/js/playground/journal.js')).asTable({RUNS})")
    assert '"\'=1+1"' in table


def test_a_run_is_written_down_as_it_was_also_if_the_next_one_fails(lab):
    page = lab
    page.evaluate("page.acts.dropLoss({ l2: 0.3 })")
    page.wait_for_function(
        "!document.body.hasAttribute('aria-busy') && page.state.asked.l2 === 0.3"
    )
    page.evaluate("page.acts.dropLoss({ formula: 'w0 +* x1' })")
    expect(page.locator("#problem")).not_to_be_empty()
    page.wait_for_function(f"{RUNS}.length === 2", timeout=30_000)
    assert page.evaluate(f"{RUNS}[1].plan.l2") == 0.3
    assert "+*" not in page.evaluate(f"{RUNS}[1].plan.formula")


def test_the_same_seed_gives_the_same_trials_within_the_ranges(lab):
    values = lab.evaluate(
        """async () => {
            const { candidates } = await import("/js/screens/search.js");
            const ranges = [{ name: "a", low: 1e-4, high: 1, log: true },
                { name: "b", low: 2, high: 9, whole: true }];
            return [3, 3, 4].map((seed) => candidates(ranges, 40, seed));
        }"""
    )
    near = lab.evaluate(
        """async () => {
            const { candidates } = await import("/js/screens/search.js");
            const range = { name: "a", low: 0.98765, high: 0.98812 };
            return candidates([range], 40, 0).map(({ a }) => a);
        }"""
    )
    assert all(0.98765 <= v <= 0.98812 for v in near)
    assert values[0] == values[1] != values[2]
    rates = [one["a"] for one in values[0]]
    assert all(1e-4 <= v <= 1 for v in rates) and {one["b"] for one in values[0]} <= set(
        range(2, 10)
    )
    # A range of four powers of ten is filled evenly over the powers.
    assert all(
        8 <= sum(low <= v < 10 * low for v in rates) <= 12 for low in (1e-4, 1e-3, 1e-2, 0.1)
    )


def test_the_interval_says_how_many_rows_it_holds(lab):
    page = lab
    page.evaluate("desk.layout = { row: ['interval', 'maths'] }")
    said = page.locator("[data-screen=interval] .said")
    expect(said).to_contain_text("of 500 new rows", timeout=30_000)
    # Its charts fill the screen.
    size = "(e) => [e.clientWidth, e.parentElement.parentElement.clientWidth]"
    assert len(set(page.locator("[data-screen=interval] .around > canvas").evaluate(size))) == 1
    share = float(re.search(r"holds ([\d.]+) %", said.inner_text())[1])
    assert 85 < share < 97
    page.locator("[data-screen=interval] select").nth(1).select_option("exact")
    way = "desk.open.find(({ kind }) => kind.name === 'interval').settings.way"
    page.wait_for_function(f"{way} === 'exact'")
    expect(said).to_contain_text("of 500 new rows")
    expect(page.locator("[data-screen=maths]")).to_contain_text("(XᵀX)⁻¹")
    # For a model that is bent in its weights there is no formula, and the other way takes over.
    page.evaluate("page.acts.dropLoss({ formula: 'w0*tanh(w1*x1) + w2*x2 + w3*x3' })")
    page.wait_for_function(f"{way} === 'cross'", timeout=30_000)
    page.get_by_role("tab", name="Problems").click()
    expect(page.locator("#pane-problems")).to_contain_text("Cross-validation is used instead")
    expect(said).to_contain_text("of 500 new rows")


def test_chances_are_held_against_what_came_true(lab):
    page = lab
    page.select_option("#example", label="Logistic regression")
    page.wait_for_function("desk.board.model?.classes", timeout=30_000)
    page.evaluate("desk.layout = 'interval'")
    expect(page.locator("[data-screen=interval] .said")).to_contain_text("Brier", timeout=30_000)
    expect(page.locator("[data-screen=interval] canvas.whole")).to_be_visible()
