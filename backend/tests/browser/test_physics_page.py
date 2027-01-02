"""The page on what typed-in equations add to a network."""

import json
from urllib.parse import quote, unquote

import pytest
from playwright.sync_api import expect
from test_page import address, alone, browser, stop  # noqa: F401

SPRING = "u'' + 0.6u' + 4u = 0\nu(0) = 1\nu'(0) = 0"
QUICK = {"neurons": 8, "layers": 1, "seed": 0, "steps": 60, "algorithm": "L-BFGS", "rate": 0.01}


def place(address, text=SPRING, high=6, **more):  # noqa: F811
    plan = {
        "text": text,
        "columns": [{"name": "t", "low": 0, "high": high}],
        "data": {"count": 12, "noise": 0.05, "until": 3.5, "gap": [1.2, 2.2]},
        "network": QUICK,
    }
    return f"{address}physics.html#{quote(json.dumps(plan | more))}"


def rest(page):
    page.wait_for_function(
        "!document.body.hasAttribute('aria-busy') && document.querySelector('#off td')",
        timeout=60_000,
    )


def after(page, change):
    """Makes a change and waits for the answer to it."""
    with page.expect_response("**/compare_physics", timeout=60_000) as answer:
        change()
    rest(page)
    return answer.value.json()


def plan_of(page):
    return json.loads(unquote(page.url.split("#")[1]))


def go_to(page, frame):
    page.evaluate(
        "(k) => { const t = document.querySelector('#time'); t.value = k;"
        "t.dispatchEvent(new Event('input')); }",
        frame,
    )


@pytest.fixture
def page(browser, address):  # noqa: F811
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    problems = []
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.goto(alone(place(address)))
    rest(page)
    yield page
    page.close()
    assert not problems


def number(text):
    """A number as the page writes it, such as 2.5×10⁻⁴."""
    text = text.translate(str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻−", "0123456789--"))
    return float(text.replace("×10", "e").replace(",", ""))


def test_the_loss_on_the_page_is_the_sum_of_its_terms(page):
    for frame in (0, 10, int(page.locator("#time").get_attribute("max"))):
        go_to(page, frame)
        said = page.locator("#numbers-now").inner_text().split(":")[1]
        sum_, total = said.split("=")
        parts = [[number(one) for one in part.split("·")] for part in sum_.split(" + ")]
        assert len(parts) == 4
        assert sum(a * b for a, b in parts) == pytest.approx(number(total), rel=0.02)


def test_all_networks_begin_the_same_and_the_equations_help_in_the_end(page):
    go_to(page, 0)
    first = page.locator("#off tr[data-method] td:nth-child(4)").all_inner_texts()
    assert len(set(first[:5])) == 1
    go_to(page, page.locator("#time").get_attribute("max"))

    def off(name):
        return number(page.locator(f"#off tr[data-method={name}] td").last.inner_text())

    assert off("physics") < off("regular") and off("physics") < off("simple")
    expect(page.locator("#say")).to_contain_text("smaller in the extrapolation")
    expect(page.locator("#rounding")).to_contain_text("On another computer")


def test_a_weight_changes_the_sum_at_once_and_then_the_training(page):
    before = page.locator("#sum").inner_text()
    weight = page.locator("[data-term='0'] .weight input[type=number]")

    def change():
        weight.fill("50")
        weight.press("Tab")

    sent = after(page, change)
    assert sent["methods"][3]["weights"][0] == 50
    assert page.locator("#sum").inner_text() != before
    assert plan_of(page)["terms"][0]["weight"] == 50
    # Without the law it is only what stands at the start.
    sent = after(page, lambda: (weight.fill("0"), weight.press("Tab")))
    assert sent["methods"][-1]["weights"][0] == 0
    expect(page.locator("[data-term='0']")).to_have_class("term off")


def test_a_term_of_ones_own(page):
    after(page, lambda: page.click("#add-term"))
    name = page.get_by_label("Name of term 5")
    expect(name).to_have_value("Own term 1")
    equation = page.get_by_label("Equation of Own term 1")
    sent = after(page, lambda: (equation.fill("u(6) = 0.1"), equation.press("Tab")))
    assert sent["kinds"][-1] == "condition"
    after(page, lambda: page.get_by_role("button", name="Remove Own term 1").click())
    expect(name).to_have_count(0)
    # What makes no sense is said, and the rest stays.
    page.click("#add-term")
    rest(page)
    equation.fill("w' = 1")
    equation.press("Tab")
    expect(page.locator("#problem")).not_to_be_empty()


def test_an_unknown_number_is_looked_for(page):
    text = "u'' + k u' + 4u = 0\nu(0) = 1\nu'(0) = 0\nk = 0.6"
    after(page, lambda: page.fill("#text", text))
    after(page, lambda: page.get_by_label("Estimate k").check())
    expect(page.locator("#found")).to_contain_text("k (true value 0.6)")
    assert plan_of(page)["sought"] == {"k": 1}


def test_another_truth_makes_the_equation_wrong(page):
    after(page, lambda: page.check("#other"))
    world = page.locator("#world")
    expect(world).to_have_value(SPRING)
    after(page, lambda: world.fill("u'' + 0.6u' + 9u = 0\nu(0) = 1\nu'(0) = 0"))
    row = page.locator("#off tr[data-method=solver] td").last
    assert number(row.inner_text()) > 0.05


def test_an_equation_that_cannot_be_read_says_why(page):
    page.fill("#text", "u + 1 = 0")
    expect(page.locator("#problem")).to_contain_text("There is no derivative in it", timeout=10_000)
    after(page, lambda: page.fill("#text", SPRING))
    expect(page.locator("#problem")).to_be_empty()


def test_the_experiment_shows_what_the_backend_measured(page):
    page.click("#tab-gain")
    page.select_option("#repeats", "3")
    page.select_option("#axis", "weight")
    found = []
    page.on("response", lambda r: found.append(r) if "measure_physics" in r.url else None)
    page.click("#measure")
    expect(page.locator("#gain-table tbody tr")).to_have_count(6, timeout=90_000)
    expect(page.locator("#measure")).to_have_text("Run")
    assert len(found) == 6 and page.locator("#gain path, #gain polyline").count() > 3
    off = sorted(one["truth"][2] for one in found[3].json()["methods"]["physics"]["off"])
    cells = page.locator("#gain-table tbody tr").nth(3).locator("td")
    assert number(cells.nth(4).inner_text().split()[0]) == pytest.approx(off[1], rel=0.06)
    # Three tries are never called a clear difference.
    expect(cells.nth(1)).to_contain_text("too few runs")


def test_a_table_of_ones_own(page):
    lines = ["time,u,extra"] + [f"{k / 5},{0.9**k},{k}" for k in range(20)]
    page.check("[name=source][value=table]", force=True)
    file = {"name": "a.csv", "mimeType": "text/csv", "buffer": "\n".join(lines).encode()}
    page.fill("#text", "u' = -k u\nk = 0.5")
    with page.expect_response("**/read_physics_table"):
        page.set_input_files("#file", file)
    expect(page.get_by_label("Column for u")).to_have_value("u")
    expect(page.get_by_label("Column for t")).to_have_value("")
    after(page, lambda: page.get_by_label("Column for t").select_option("time"))
    expect(page.locator("#judged")).to_contain_text("held-out")
    # The table itself is not put into the address.
    assert "#" not in page.url


def test_a_link_brings_everything_back(page, browser):  # noqa: F811
    after(page, lambda: page.get_by_role("button", name="Remove Initial condition (2)").click())
    table = page.locator("#off").inner_text()
    other = browser.new_page(viewport={"width": 1440, "height": 900})
    other.goto(page.url)
    rest(other)
    expect(other.locator("#terms [data-term]")).to_have_count(4)
    rest(other)
    assert other.locator("#off").inner_text() == table
    other.close()


@pytest.mark.parametrize("example", range(8))
def test_every_example_runs_on_a_phone(browser, address, example):  # noqa: F811
    context = browser.new_context(
        viewport={"width": 390, "height": 760}, is_mobile=True, has_touch=True
    )
    page = context.new_page()
    page.add_init_script("localStorage.setItem('tour-physics', 'seen')")
    page.goto(alone(place(address)))
    rest(page)
    after(page, lambda: page.select_option("#example", str(example)))
    stop(page)
    expect(page.locator("#problem")).to_be_empty()
    assert page.evaluate("document.documentElement.scrollWidth") <= 390
    # The moments above the bar are no keys here: behind the three dots they have rows for a finger.
    small = page.evaluate(
        "[...document.querySelectorAll('button')].filter((b) => b.offsetParent"
        " && getComputedStyle(b).pointerEvents !== 'none'"
        " && b.getBoundingClientRect().height < 40).map((b) => b.outerHTML)"
    )
    assert not small
    context.close()
