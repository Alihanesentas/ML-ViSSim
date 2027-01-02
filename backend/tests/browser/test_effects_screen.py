"""The screen "Sensitivity" of the lab: what every weight does to the cost and the predictions."""

import pytest
from playwright.sync_api import expect
from test_compare_surfaces import number
from test_experiments import lab  # noqa: F401
from test_page import address, browser  # noqa: F401

ROWS = """() => [...document.querySelectorAll('.effects tbody tr')].map((row) =>
    [...row.querySelectorAll('button, td')].map((one) => one.textContent))"""


def open_screen(page):
    page.evaluate("desk.layout = { row: ['sensitivity', 'maths'] }")
    page.wait_for_function("document.querySelector('.effects tbody tr')", timeout=30_000)


def test_the_page_and_the_backend_agree_on_every_change(lab):  # noqa: F811
    """The page can calculate the cost itself, so both are asked for every weight and every move."""
    page = lab
    open_screen(page)
    found = page.evaluate("""async () => {
      const { model, table, step } = desk.board, { result } = page.state;
      const at = model.weightsAt(step), count = table.y.length;
      const { reach } = desk.open.find(({ kind }) => kind.name === 'sensitivity');
      const told = await reach.ask('weight_effects', { at });
      const cost = (w) => {
        const all = { ...result.fixed, ...w, ...table.columns, y: table.y };
        return result.costs(all, count).at(-1).reduce((a, b) => a + b, 0) / count;
      };
      const moved = (name, part) => cost({ ...at, [name]: at[name] * (1 + part) }) - cost(at);
      return { told, mine: told.weights.map((one) => told.moves.map((part) => moved(one, part))) };
    }""")
    assert len(found["mine"]) == len(found["told"]["weights"]) > 1
    for mine, theirs in zip(found["mine"], found["told"]["changes"], strict=True):
        assert mine == pytest.approx(theirs, abs=1e-9)


def test_the_list_is_sorted_and_a_weight_can_be_chosen(lab):  # noqa: F811
    page = lab
    open_screen(page)
    rows = page.evaluate(ROWS)
    sizes = [max(abs(number(v.removeprefix("+"))) for v in row[-4:]) for row in rows]
    assert sizes == sorted(sizes, reverse=True)
    expect(page.locator(".effects [aria-pressed=true]")).to_have_text(rows[0][0])
    name = rows[-1][0]
    page.locator(".effects tbody button").last.click()
    expect(page.locator(".effects [aria-pressed=true]")).to_have_text(name)
    expect(page.locator(".effects figcaption")).to_contain_text(f"while {name} goes from")
    assert page.evaluate("desk.board.marked.name") == name
    expect(page.locator("[data-screen=maths]")).to_contain_text(f"Change of C for {name}")
    # An earlier step has other weights, and with them other numbers.
    page.evaluate("""() => { const bar = document.querySelector('#time');
        bar.value = 1; bar.dispatchEvent(new Event('input')); }""")
    expect(page.locator("[data-screen=sensitivity] .said")).to_contain_text(
        "step 1,", timeout=15_000
    )
    assert page.evaluate(ROWS) != rows


@pytest.mark.parametrize("wide, columns", [(1440, 8), (390, 6)])
def test_the_largest_moves_are_never_cut_off(lab, wide, columns):  # noqa: F811
    """A narrow window leaves out the moves of 1 %, which the derivatives nearly say already."""
    page = lab
    page.set_viewport_size({"width": wide, "height": 844})
    open_screen(page)
    shown = page.evaluate("""() => [...document.querySelectorAll('.effects thead th')]
        .filter((one) => one.checkVisibility()).map((one) => one.innerText)""")
    assert len(shown) == columns
    assert shown[-1].startswith("ΔC") and shown[-1].endswith("+10 %")
    page.wait_for_function("""() => { const list = document.querySelector('.effects .listed');
        return list.scrollWidth <= list.clientWidth; }""")
