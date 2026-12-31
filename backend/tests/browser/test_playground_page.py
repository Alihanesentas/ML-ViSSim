"""The page for models of one's own, by itself. What the lab makes of it is in test_desk.py."""

import math
import re

import pytest
from playwright.sync_api import expect
from test_compare_surfaces import number
from test_page import address, alone, browser, opened  # noqa: F401

READY = "!document.body.hasAttribute('aria-busy') && document.querySelector('#numbers .run')"
TABLE = "size,rooms,age,price\n" + "\n".join(
    f"{40 + 7 * k % 90},{1 + k % 4},{k * 13 % 50},{100 + 3 * (40 + 7 * k % 90) - k * 13 % 50}"
    for k in range(60)
)


@pytest.fixture
def page(browser, address):  # noqa: F811
    with opened(browser, f"{address}playground.html", reduced_motion="reduce") as page:
        page.select_option("#example", label="Linear regression with three columns")
        settled(page)
        yield page


def settle(page):
    page.wait_for_timeout(150)
    page.wait_for_function(READY)


def to_the_end(page):
    page.locator("#time").evaluate("t => { t.value = t.max; t.dispatchEvent(new Event('input')); }")


def write(page, formula):
    page.locator("[name=writing][value=text]").evaluate("radio => radio.click()")
    page.locator("#formula").fill(formula)
    page.locator("#formula").press("Enter")
    settle(page)


def weights(page):
    return [
        name.replace("\n", "") for name in page.locator("#weights .weight > span").all_inner_texts()
    ]


def settled(page):
    """After a change with the mouse or the keys the page waits a moment for more of them."""
    page.wait_for_timeout(700)
    page.wait_for_function(READY)


def symbol(page, tab, name):
    page.locator("#palette-tabs button", has_text=tab).click()
    page.locator(f'#palette button[aria-label^="{name}"]').first.click()


def text(page):
    """The formula as the boxes say it."""
    return page.locator("#formula").input_value()


def test_a_formula_makes_its_own_weights(page):
    write(page, "slope * x1 + bend * x2^2 + shift")
    assert sorted(weights(page)) == ["bend", "shift", "slope"]
    expect(page.locator("#read")).to_contain_text("3 weights")
    assert set(page.locator("#axis0 option").all_inner_texts()) == {"slope", "bend", "shift"}
    # The numbers written into the model are those of the last step.
    page.click("#tab-values")
    assert page.locator("#values tbody tr").count() == 3
    assert "shift" not in page.locator("#written").inner_text()


def test_what_cannot_be_read_is_explained_and_the_page_goes_on(page):
    write(page, "w0 + w1 * x1")
    page.locator("#formula").fill("w0 + w1 * x9")
    page.locator("#formula").press("Enter")
    expect(page.locator("#problem")).to_contain_text("no column x9")
    write(page, "w0 + w1 * x1")
    expect(page.locator("#problem")).to_have_text("")
    assert weights(page) == ["w0", "w1"]


def test_the_curve_is_what_the_model_predicts(page):
    """The page calculates the predictions itself. They have to be those of the backend."""
    with page.expect_response("**/run_playground") as answer:
        page.select_option("#example", label="A neural network as a formula")
    settle(page)
    seen = answer.value.json()
    assert len(seen["learned"]) == 10
    cost = page.evaluate(
        """async (answer) => {
            const { running } = await import("./js/core/formula.js");
            const { floats } = await import("./js/core/page.js");
            const run = answer.runs[0], path = floats(run.path), n = answer.learned.length;
            const last = path.slice(-n);
            const w = Object.fromEntries(answer.learned.map((name, i) => [name, last[i]]));
            const { columns, y } = answer.seen;
            const costs = running(answer.reading.cost)({ ...w, ...columns, y }, y.length);
            return costs.reduce((sum, cost) => sum + cost, 0) / costs.length;
        }""",
        seen,
    )
    assert cost == pytest.approx(seen["runs"][0]["cost"][-1], rel=1e-5)
    expect(page.locator("#guess-plot path").first).to_be_visible()


@pytest.mark.parametrize("example", range(21))
def test_every_example_works(page, example):
    page.select_option("#example", str(example))
    settle(page)
    assert page.locator("#message").inner_text() == ""
    assert page.locator("#example-text").inner_text()
    assert "Diverged" not in page.locator("#numbers").inner_text()


def test_a_table_brings_its_columns(page):
    page.locator("[name=source][value=table]").evaluate("radio => radio.click()")
    file = {"name": "homes.csv", "mimeType": "text/csv", "buffer": TABLE.encode()}
    page.set_input_files("#file", file)
    expect(page.locator("#file-note")).to_contain_text("60 rows, 4 columns")
    settle(page)
    assert page.locator("#side0 option").all_inner_texts() == ["size", "rooms", "age"]
    assert weights(page) == ["w0", "w1", "w2", "w3"]
    page.select_option("#target", "size")
    settle(page)
    assert page.locator("#side0 option").all_inner_texts() == ["rooms", "age", "price"]
    # A table is private: it is not written into the address.
    assert "#" not in page.url


def test_another_cut_shows_the_place_of_that_step(page):
    page.select_option("#axis0", "w3")
    settle(page)
    page.locator("#time").evaluate("t => { t.value = 3; t.dispatchEvent(new Event('input')); }")
    page.click("#cut")
    settle(page)
    expect(page.locator("#about-cut")).to_contain_text("current values of Adam")
    expect(page.locator("#now")).to_contain_text("Step 3 of")


def test_a_weight_can_be_kept_and_a_link_brings_everything_back(page):
    page.get_by_label("Initial value of w0").fill("0.75")
    page.get_by_label("Train w0").uncheck()
    settle(page)
    page.click("#tab-values")
    expect(page.locator("#values .still")).to_contain_text("0.75")
    page.wait_for_function("location.hash.includes('0.75')")
    page.reload()
    settle(page)
    expect(page.get_by_label("Train w0")).not_to_be_checked()
    assert page.get_by_label("Initial value of w0").input_value() == "0.75"


def test_algorithms_can_be_added_changed_and_removed(page):
    page.click("#add")
    settle(page)
    assert page.locator("#numbers .run").count() == 3
    page.locator("#walkers select[aria-label=Algorithm]").first.select_option("OwnRule")
    settle(page)
    assert re.search("custom rule", page.locator("#numbers .run").first.inner_text(), re.I)
    page.locator("#walkers .remove").last.click()
    settle(page)
    assert page.locator("#numbers .run").count() == 2


@pytest.mark.parametrize("example", [1, 10])
def test_a_phone_shows_everything_without_sliding_sideways(browser, address, example):  # noqa: F811
    size = {"width": 390, "height": 844}
    with opened(browser, f"{address}playground.html", viewport=size) as page:
        page.select_option("#example", str(example))
        settle(page)
        assert page.evaluate("document.documentElement.scrollWidth") == 390
        for box in page.locator("main button:visible, main input[type=number]:visible").all():
            if box.evaluate("b => !b.closest('#view, .tabs, #palette-tabs, .scroll')"):
                place = box.bounding_box()
                assert place["x"] >= 0 and place["x"] + place["width"] <= 390


def test_a_model_is_built_from_symbols_alone(page):
    page.select_option("#example", label="Damped oscillation")
    settle(page)
    page.click("#formula-field")
    page.keyboard.press("ControlOrMeta+a")
    page.keyboard.press("Backspace")
    symbol(page, "Names", "a")
    symbol(page, "Basics", "·")
    symbol(page, "Functions", "sin")
    symbol(page, "Names", "b")
    symbol(page, "Names", "x")
    page.keyboard.press("ArrowRight")
    symbol(page, "Basics", "+")
    symbol(page, "Σ", "sum")
    expect(page.locator("#read")).to_contain_text("Fill the empty boxes")
    symbol(page, "Names", "c")
    symbol(page, "Σ", "w[")
    page.keyboard.type("i")
    assert text(page) == "a * sin(b x) + sum(i, 1, 3, c[i])"
    symbol(page, "Basics", "⌫")
    assert text(page) == "a * sin(b x) + sum(i, 1, 3, c[])"
    symbol(page, "Names", "α")
    symbol(page, "Basics", "←")
    symbol(page, "Basics", "→")
    symbol(page, "Basics", "⌫")
    page.keyboard.type("i")
    settled(page)
    assert weights(page) == ["a", "b", "c1", "c2", "c3"]
    assert page.locator("#message").inner_text() == ""


@pytest.mark.parametrize(
    ("keys", "written"),
    [
        ("a*x^2 +b", "a * x^2 + b"),
        ("1/2 x", "1/2*x"),
        ("a/(b+x) -c", "a/(b + x) - c"),
        ("sqrt(x)+w_1 ", "sqrt(x) + w[1]"),
        ("sum(i,1,3,a_i x)+b", "sum(i, 1, 3, a[i]*x) + b"),
        ("if(x<=0,a,b)", "if(x <= 0, a, b)"),
        ("2a x/3", "2a x/3"),
    ],
)
def test_typing_makes_the_same_boxes(page, keys, written):
    page.click("#formula-field")
    page.keyboard.press("ControlOrMeta+a")
    page.keyboard.press("Backspace")
    page.keyboard.type(keys)
    assert text(page) == written


def test_choosing_a_part_wraps_it_and_everything_can_be_taken_back(page):
    page.click("#formula-field")
    page.keyboard.press("ControlOrMeta+a")
    before = "w0 + w1 * x1 + w2 * x2 + w3 * x3"
    symbol(page, "Functions", "tanh")
    assert text(page) == f"tanh({before})"
    page.click("#undo")
    assert text(page) == before
    page.click("#redo")
    assert text(page) == f"tanh({before})"
    page.keyboard.press("ControlOrMeta+z")
    assert text(page) == before


def test_a_building_block_brings_its_own_weights(page):
    page.click("#formula-field")
    page.keyboard.press("End")
    page.keyboard.type("+")
    page.locator("#palette-tabs button", has_text="Building").click()
    page.locator('#palette button[aria-label="Hidden layer"]').click()
    expect(page.locator("#weights .weight > span")).to_have_count(4 + 4 * 3 + 4 + 4 + 1)
    settled(page)
    assert page.locator("#formula-field .line").count() == 2
    assert page.locator("#message").inner_text() == ""


MORE = [
    "a/b/c*x", "-x^2/2 a", "a^-x^2", "2^3^x a", "(a+b)(x-1)/x", "a/2x", "f(u)=u/2\nf(x)/a*f(2)",
    "a x²+√x/3", "1e-3 a x", "a-(b-x)", "max(a, x)^2/x", "a·x−3", "(a/x)^2 x", "-(a+x)/-b",
]  # fmt: skip


def test_boxes_and_text_mean_the_same(page):
    """Every example goes into boxes and comes back as the same calculation."""
    different = page.evaluate(
        r"""async (more) => {
            const { read, write } = await import("./js/playground/boxes.js");
            const { EXAMPLES } = await import("./js/playground/examples.js");
            const { running } = await import("./js/core/formula.js");
            const { post } = await import("./js/core/api.js");
            const again = (text) => text && read(text).map(write).join("\n"), wrong = [];
            const plans = EXAMPLES.map(([, , plan]) => plan).filter((plan) => !plan.law)
                .map((plan) => [plan.formula, plan.loss]);
            for (const [formula, loss] of [...plans, ...more.map((text) => [text, "(p-y)^2"])]) {
                const ten = Array.from({ length: 10 }, (_, k) => `x${k + 1}`);
                const columns = /x1|x\[/.test(formula) ? ten : ["x"];
                const [a, b] = await Promise.all([(text) => text, again].map(
                    async (way) => {
                        const body = { formula: way(formula), loss: way(loss), columns };
                        const read = await post("read_model", body);
                        const names = [...read.weights, "y", ...columns];
                        const values = names.map((name, k) => [name, 0.4 + 0.13 * k]);
                        return running(read.cost)(Object.fromEntries(values), 1)[0];
                    }));
                if (!(Math.abs(a - b) <= 1e-9 * Math.abs(a))) wrong.push([formula, a, b]);
            }
            return wrong;
        }""",
        MORE,
    )
    assert different == []


def test_a_dragged_weight_moves_the_curve_at_once(page):
    page.select_option("#example", label="Piecewise linear with a free breakpoint")
    settle(page)
    curve = page.locator("#guess-plot path").first
    slider = page.get_by_label("a, slider", exact=True)
    before = curve.get_attribute("d")
    slider.evaluate("s => { s.value = 1.5; s.dispatchEvent(new Event('input')); }")
    assert curve.get_attribute("d") != before
    told = float(page.locator("#by-hand").inner_text().split("Cost here: ")[1])
    with page.expect_response("**/run_playground") as answer:
        slider.evaluate("s => s.dispatchEvent(new Event('change'))")
    assert told == pytest.approx(answer.value.json()["runs"][0]["cost"][0], rel=1e-3)


def test_the_algorithms_can_go_on_from_where_they_stand(page):
    settle(page)
    last = page.locator("#numbers .value").first.inner_text().split()[0]
    page.click("#take")
    settle(page)
    page.click("#reset")
    first = page.locator("#numbers .value").first.inner_text().split()[0]
    assert float(first) == pytest.approx(float(last), rel=1e-3)


def test_the_map_shows_two_columns(page):
    page.select_option("#example", label="A network with two layers")
    settle(page)
    page.locator("[name=show][value=map]").evaluate("radio => radio.click()")
    page.locator("#time").evaluate("t => { t.value = 9; t.dispatchEvent(new Event('input')); }")
    drawn = "() => { const c = document.querySelector('#map'); return c.toDataURL().length; }"
    size = page.evaluate(drawn)
    page.select_option("#whose", "hand")
    assert size > 5000 and page.evaluate(drawn) != size


def test_a_cost_without_data_needs_no_rows(page):
    write(page, "(a - 1)^2 + (b + 2)^2")
    page.locator("[name=goal][value=lowest]").evaluate("radio => radio.click()")
    settle(page)
    assert page.locator("#data-part").is_hidden()
    page.click("#tab-values")
    expect(page.locator("#values tbody")).to_contain_text("a")


def test_the_formula_can_be_made_small_and_opened_again(page):
    settle(page)
    high = page.locator("#stage").bounding_box()["height"]
    page.click("#fold")
    expect(page.locator("#palette")).to_be_hidden()
    expect(page.locator("#formula-field")).to_be_hidden()
    assert page.locator("#stage").bounding_box()["height"] > high + 100
    # Another example is shown in the small line, and it stays small on the next visit.
    page.select_option("#example", label="Fourier series")
    settle(page)
    expect(page.locator("#small-formula")).to_contain_text("sin")
    page.reload()
    settle(page)
    expect(page.locator("#palette")).to_be_hidden()
    page.click("#small-formula")
    expect(page.locator("#palette")).to_be_visible()


def test_more_settings_change_the_data_and_the_cost_and_come_back_with_the_link(page):
    page.select_option("#example", label="Piecewise linear with a free breakpoint")
    settle(page)
    page.locator("summary", has_text="More about the data").click()
    page.locator("summary", has_text="More about the training").click()
    with page.expect_response("**/run_playground") as answer:
        page.get_by_label("Distribution of x").select_option("even")
    assert answer.value.json()["seen"]["columns"]["x"]
    settle(page)
    cost = page.locator("#by-hand").inner_text()
    page.get_by_label("L2 penalty", exact=True).fill("0.5")
    page.keyboard.press("Enter")
    settled(page)
    assert page.locator("#by-hand").inner_text() != cost
    page.wait_for_function("decodeURIComponent(location.hash).includes('\"l2\":0.5')")
    page.reload()
    settle(page)
    assert page.get_by_label("Distribution of x").input_value() == "even"
    assert page.locator("#message").inner_text() == ""


def choose_goal(page, goal):
    page.locator(f"[name=goal][value={goal}]").evaluate("radio => radio.click()")
    settle(page)


def type_law(page, text):
    page.locator("#law").fill(text)
    page.locator("#law").blur()
    settle(page)


def off(page):
    to_the_end(page)
    return number(re.search(r"solution up to (\S+)", page.locator("#numbers").inner_text())[1])


def test_any_equation_makes_its_network_and_its_conditions(page):
    choose_goal(page, "solve")
    type_law(page, "dy/dx = -2 x y\ny(0) = 3")
    assert page.locator("#problem").inner_text() == ""
    # The name y is taken by the data, and the page says so.
    assert "called u" in page.locator("#law-notes").inner_text()
    assert off(page) < 0.1
    page.click("#made-of")
    assert page.locator(".equation input.as-text").evaluate_all("all => all.map(i => i.value)") == [
        "diff(u, x) = -2 x u",
        "at(u, x, 0) = 3",
    ]
    type_law(page, "u_t = 0.3 u_xx")
    assert page.locator(".equation").count() == 4
    assert page.locator("#inside-maps").is_visible()
    page.locator("[name=show][value=map]").evaluate("radio => radio.click()")
    assert page.locator("#map").is_visible() and page.locator("#inside").is_hidden()
    # Another range moves the condition at its end.
    page.get_by_label("End of x", exact=True).fill("2")
    page.get_by_label("End of x", exact=True).blur()
    settle(page)
    assert "at(u, x, 2) = 0" in page.locator("#equation-list").evaluate(
        "list => [...list.querySelectorAll('input.as-text')].map(i => i.value)"
    )
    type_law(page, "u'' + = 3")
    assert "ends too early" in page.locator("#problem").inner_text()
    type_law(page, "u' = -u")
    assert page.locator("#problem").inner_text() == ""
    page.reload()
    settle(page)
    assert page.locator("#law").input_value() == "u' = -u"
    choose_goal(page, "learn")
    assert page.locator("#own-law").is_hidden() and page.locator("#formula-field").is_visible()
    assert page.locator("#message").inner_text() == ""
    choose_goal(page, "solve")
    assert page.locator("#law").input_value() == "u' = -u"


def test_a_system_shows_each_of_its_functions(page):
    page.select_option("#example", label="Lotka–Volterra")
    settle(page)
    assert page.locator("#shown option").all_inner_texts() == ["u", "v"]
    drawn = page.locator("#assembled").inner_html()
    page.locator("[name=show][value=fit]").evaluate("radio => radio.click()")
    before = page.locator("#guess-plot").inner_html()
    page.select_option("#shown", "v")
    settle(page)
    assert page.locator("#formula").input_value().endswith("\nv")
    assert page.locator("#guess-plot").inner_html() != before
    page.locator("[name=show][value=inside]").evaluate("radio => radio.click()")
    assert page.locator("#assembled").inner_html() not in ("", drawn)
    assert off(page) < 0.1


def test_what_was_made_can_be_changed_by_hand(page):
    page.select_option("#example", label="Parameter estimation")
    settle(page)
    to_the_end(page)
    k, s = re.findall(r"= ([\d.]+)", page.locator(".sought").inner_text())
    assert float(k) == pytest.approx(0.6, abs=0.1) and float(s) == pytest.approx(4, abs=0.15)
    page.click("#made-of")
    line = page.locator(".equation .editor").nth(1)
    expect(line).to_have_text(re.compile(r"u\s*=\s*y"))
    line.click()
    page.keyboard.press("End")
    page.keyboard.type("+0")
    page.wait_for_timeout(700)
    settle(page)
    assert page.locator("#eq1").input_value() == "u = y + 0"
    page.reload()
    settle(page)
    assert page.locator("#eq1").input_value() == "u = y + 0"
    count = page.locator(".equation").count()
    page.click("#made-of")
    page.click("#add-equation")
    page.wait_for_timeout(700)
    settle(page)
    assert page.locator(".equation").count() == count + 1
    page.get_by_label(f"Remove equation {count + 1}").click()
    settle(page)
    assert page.locator("#message").inner_text() == ""


def test_the_list_of_pages_leads_to_the_equations(page):
    page.locator(".pages > details > summary").click()
    page.get_by_role("link", name="PINN equation solver").click()
    page.wait_for_url("**goal=solve*")
    page.goto(alone(f"{page.url.split('playground.html')[0]}playground.html?goal=solve"))
    settle(page)
    assert page.locator("#law").is_visible() and page.locator("#law").input_value()
    assert (
        page.locator(".pages > details > summary").inner_text().startswith("PINN equation solver")
    )
    assert page.locator("#message").inner_text() == ""


def test_an_equation_and_a_table_together_find_the_numbers_of_the_law(page, tmp_path):
    choose_goal(page, "solve")
    type_law(page, "u' = -k u\nu = y")
    rows = [(0.05 * i, 2 * math.exp(-0.7 * 0.05 * i)) for i in range(80)]
    table = tmp_path / "cooling.csv"
    table.write_text("t,warmth\n" + "\n".join(f"{t:.4f},{u:.5f}" for t, u in rows))
    page.locator("[name=source][value=table]").evaluate("radio => radio.click()")
    page.set_input_files("#file", table)
    page.wait_for_function("document.querySelector('#file-note').innerText.includes('cooling')")
    settle(page)
    assert page.locator("#law").input_value() == "u' = -k u\nu = y"
    # The table says how it begins. An invented u(0) = 1 would be against it.
    assert page.locator(".equation").count() == 2
    to_the_end(page)
    k = re.search(r"k = ([\d.]+)", page.locator(".sought").inner_text())
    assert float(k[1]) == pytest.approx(0.7, abs=0.03)
    type_law(page, "u_x = -u")
    assert "no such column" in page.locator("#problem").inner_text()


def at_step(page, step):
    page.locator("#time").evaluate(
        "(t, step) => { t.value = step; t.dispatchEvent(new Event('input')); }", step
    )


def card(page, number):
    return page.locator("#one-step section").nth(number - 1).inner_text()


def test_the_training_of_an_equation_can_be_seen_from_inside(page):
    page.select_option("#example", label="Damped spring")
    settle(page)
    assert page.locator("[name=show][value=inside]").is_checked()
    at_step(page, 0)
    start = page.locator("#assembled").inner_html()
    # Eight neurons with what is added to all of them, the network, and the name of the solution.
    assert page.locator("#assembled path").count() == 11
    assert "t = 2.4" in card(page, 1) and "Condition 2 ×10" in card(page, 3)
    at_step(page, 40)
    assert page.locator("#assembled").inner_html() != start
    assert "L-BFGS updates the weights" in card(page, 4) and "→" in card(page, 4)
    before = card(page, 1)
    page.get_by_label("Look at t").fill("1.2")
    assert "t = 1.2" in card(page, 1) and card(page, 1) != before
    to_the_end(page)
    assert "→" not in card(page, 4)
    # The record begins with the equations, each with its part of the cost and its pull.
    assert page.locator("#tab-shares").get_attribute("aria-selected") == "true"
    for name in ("shares", "pulls"):
        assert page.locator(f"#{name} [clip-path*=past] path").count() == 3
    assert page.locator("#tab-found").is_hidden()
    page.select_option("#whose", "hand")
    assert page.locator("#one-step section").count() == 2
    choose_goal(page, "learn")
    settle(page)
    assert page.locator("#inside").is_hidden() and page.locator("#inside-part").is_hidden()
    assert page.locator("#tab-cost").get_attribute("aria-selected") == "true"
    assert page.locator("#message").inner_text() == ""


def test_a_long_range_can_grow_piece_by_piece(page):
    page.select_option("#example", label="Logistic growth")
    settle(page)
    page.get_by_label("End of t", exact=True).fill("5")
    page.get_by_label("End of t", exact=True).press("Tab")
    settle(page)
    to_the_end(page)
    assert "up to 1" in page.locator("#numbers").inner_text()
    page.select_option("#pieces", "5")
    settle(page)
    assert "stuck" in page.locator("#about-pieces").inner_text()
    at_step(page, 70)
    assert page.locator("#now").inner_text().endswith("t up to 2")
    assert "collocation points up to 2" in page.locator("#broken").text_content()
    to_the_end(page)
    assert "up to" not in page.locator("#now").inner_text()
    assert re.search(r"solution up to (0\.00|.*10⁻)", page.locator("#numbers").inner_text())
    page.reload()
    settle(page)
    assert page.locator("#pieces").input_value() == "5"
    type_law(page, "u'' = -1\nu(0) = 0\nu(1) = 0")
    assert page.locator("#pieces").is_disabled()


def test_other_networks_say_whether_an_answer_can_be_trusted(page):
    page.select_option("#example", label="Logistic growth")
    settle(page)
    to_the_end(page)
    trust = page.locator("#trust")
    assert "error against the numerical solution" in trust.inner_text()
    assert "bad" not in (trust.get_attribute("class") or "")
    page.get_by_label("End of t", exact=True).fill("5")
    page.get_by_label("End of t", exact=True).press("Tab")
    settle(page)
    to_the_end(page)
    assert "Not reliable" in trust.inner_text() and "of the terms" in trust.inner_text()
    lines = page.locator("#assembled path").count()
    page.click("#check")
    page.wait_for_selector("#check", state="hidden", timeout=60000)
    assert "4 other networks" in trust.inner_text()
    # Four curves, and one without points for their name.
    assert page.locator("#assembled path").count() == lines + 5
    page.click("#better")
    settle(page)
    to_the_end(page)
    assert page.locator("#pieces").input_value() == "5"
    assert "bad" not in (trust.get_attribute("class") or "")
    # It speaks of the end, so it is gone before it.
    at_step(page, 10)
    assert trust.is_hidden()
    choose_goal(page, "learn")
    settle(page)
    to_the_end(page)
    assert trust.is_hidden() and page.locator("#message").inner_text() == ""


def test_the_numbers_of_a_law_can_be_followed(page):
    page.select_option("#example", label="Parameter estimation")
    settle(page)
    page.click("#tab-found")
    # What is to come is drawn faintly, and what has been once more on top of it.
    assert page.locator("#found [clip-path*=past] path").count() == 2
    assert "true k = 0.6" in page.locator("#found").text_content()
    to_the_end(page)
    assert re.search(r"k = 0\.[56]", page.locator("#found-keys").inner_text())


def test_two_variables_show_maps_and_a_system_lets_one_choose_the_law(page):
    page.select_option("#example", label="Heat equation")
    settle(page)
    assert page.locator("#inside-maps").is_visible() and page.locator("#tiles").is_visible()
    assert page.locator("#look-at input").count() == 2
    picture = "canvas => canvas.toDataURL()"
    end = page.locator("#inside-maps").evaluate(picture)
    at_step(page, 5)
    assert page.locator("#inside-maps").evaluate(picture) != end
    type_law(page, "u_t = v_x\nv_t = u_x")
    assert page.locator("#which-law option").all_inner_texts() == ["Equation 1", "Equation 2"]
    first = page.locator("#inside-maps").evaluate(picture)
    page.select_option("#which-law", label="Equation 2")
    assert page.locator("#inside-maps").evaluate(picture) != first


@pytest.mark.parametrize("width", [390, 760, 1000, 1280])
def test_the_view_from_inside_covers_nothing_else(page, width):
    page.set_viewport_size({"width": width, "height": 900})
    page.select_option("#example", label="Lotka–Volterra")
    settle(page)
    boxes = [page.locator(name).bounding_box() for name in ("#one-step", "#player", "#record")]
    assert all(box["x"] >= 0 and box["x"] + box["width"] <= width for box in boxes)
    steps, player, record = boxes
    assert steps["y"] + steps["height"] <= player["y"]
    assert player["y"] + player["height"] <= record["y"]
    facts = page.locator("#facts").bounding_box()
    below = facts["y"] >= player["y"] + player["height"]
    assert below or facts["x"] >= player["x"] + player["width"]
