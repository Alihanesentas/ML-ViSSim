"""The tab "Sensitivity" of the labs: every point of a curve is a run of the backend."""

import json

import pytest
from playwright.sync_api import expect
from test_lab_page import open_lab, page, plan, ready  # noqa: F401
from test_page import SEEN, address, browser  # noqa: F401

from labs import LABS
from labs.lab import Choice

DONE = "/^[0-9]+ runs$/.test(document.querySelector('#sense-progress').textContent)"
POINTS = """() => [...document.querySelectorAll('#sense-curve [data-value]')]
    .map((one) => [Number(one.dataset.value), one.getAttribute('aria-label')])"""
SHORT = "async ([v, digits]) => (await import('/js/core/format.js')).short(v, digits)"
LENGTH = "JSON.parse(decodeURIComponent(location.hash.slice(1))).length"
RMS = "RMS error to the true function"


def outcome(title, line=None):
    return json.dumps({"title": title, "line": line}, separators=(",", ":"), ensure_ascii=False)


def sweep(page, **asked):  # noqa: F811
    page.get_by_role("tab", name="Sensitivity").click()
    for name, value in asked.items():
        page.select_option(f"#sense-{name}", value)
    page.wait_for_function(DONE, timeout=90_000)


def shown(page, value, digits=4):  # noqa: F811
    return page.evaluate(SHORT, [value, digits])


def usual(lab, method):
    one = LABS[lab]
    return {"method": method} | {
        s.name: next(iter(s.options)) if isinstance(s, Choice) else s.value
        for s in (*one.settings, *one.methods[method].settings)
    }


def by_hand(page, rule):  # noqa: F811
    """Every run gives what `rule` says of its settings, so the answer is known without a run."""
    asked = []

    def answer(route):
        body = json.loads(route.request.post_data)
        asked.append(body)
        value = rule(body)
        frames = [{"step": k, "marks": {RMS: value, "width of the band": k}} for k in (0, 1)]
        route.fulfill(json={"frames": frames})

    page.route("**/lab_numbers/*", answer)
    return asked


@pytest.mark.parametrize(
    ("lab", "method", "setting", "title", "line"),
    [
        ("curves", "gp", "length", RMS, None),
        ("bandits", "thompson", "machines", "regret", None),
        # Its orbit leaves the picture with some numbers of points. Those runs have no number.
        ("energy", "ordinary", "rows", "position error", None),
    ],
)
def test_every_point_is_a_run_of_the_backend(page, address, lab, method, setting, title, line):  # noqa: F811
    open_lab(page, address, lab)
    sweep(page, setting=setting, outcome=outcome(title, line))
    points, lost = page.evaluate(POINTS), 0
    dial = next(
        s for s in (*LABS[lab].settings, *LABS[lab].methods[method].settings) if s.name == setting
    )
    values = [value for value, _ in points]
    assert values == sorted(values) and values[0] == dial.low and values[-1] == dial.high
    assert len(values) >= min(13, dial.high - dial.low + 1 if dial.whole else 13)
    for value, said in points:
        body = usual(lab, method) | {setting: value, "last": True}
        end = page.request.post(f"{address}run_lab/{lab}", data=body).json()["frames"][0]["marks"]
        if end[title] is None:
            lost += 1
            assert "no finite value" in said
        else:
            assert f": {shown(page, end[title])}" in said
    words = page.locator("#sense-words")
    if lost:
        expect(words).to_contain_text("No finite value at")
    assert (lost > 0) == (lab == "energy")


def test_the_largest_effect_stands_on_top(page, address):  # noqa: F811
    # The points go from 0 to 80, the gap from 0 to 1.2, the noise from 0 to 1. A tenth of each
    # slider down and up, times what the rule gives for one: 16 * 0.02, 0.24 * 1 and 0.2 * 8.
    dials = {s.name: s for s in LABS["curves"].settings}
    much = {"noise": 8, "rows": 0.02, "gap": -1}
    open_lab(page, address, "curves")
    by_hand(page, lambda body: 50 + sum(k * body[name] for name, k in much.items()))
    sweep(page, outcome=outcome(RMS))
    page.get_by_role("button", name="All settings").click()
    page.wait_for_function(DONE)
    sides = {}
    for name in much:
        dial, tenth = dials[name], 0.1 * (dials[name].high - dials[name].low)
        sides[name] = [dial.value - tenth, dial.value + tenth]
        if dial.whole:
            sides[name] = [round(v) for v in sides[name]]
    swing = {name: abs(much[name] * (b - a)) for name, (a, b) in sides.items()}
    order = sorted(much, key=swing.get, reverse=True)
    rows = page.locator("#sense-rows button")
    names = rows.evaluate_all("(all) => all.map((one) => one.dataset.of)")
    assert names[:3] == order and len(names) == len(LABS["curves"].settings) + len(
        LABS["curves"].methods["gp"].settings
    )
    base = 50 + sum(k * dials[name].value for name, k in much.items())
    for name in much:
        row = page.locator(f"#sense-rows [data-of={name}]")
        ends = [base + much[name] * (v - dials[name].value) for v in sides[name]]
        assert row.locator(".result").all_inner_texts() == [shown(page, v) for v in ends]
    # One click opens the curve of that setting.
    page.locator("#sense-rows [data-of=gap]").click()
    expect(page.locator("#sense-setting")).to_have_value("gap")


def test_a_point_sets_the_setting_and_the_curve_stays(page, address):  # noqa: F811
    open_lab(page, address, "curves")
    sweep(page, setting="length", outcome=outcome(RMS))
    asked = []
    page.on("request", lambda one: "lab_numbers" in one.url and asked.append(one.url))
    value, said = page.evaluate(POINTS)[2]
    page.locator("#sense-curve [data-value]").nth(2).click()
    page.wait_for_function(
        "(v) => JSON.parse(decodeURIComponent(location.hash.slice(1))).length === v", arg=value
    )
    ready(page)
    page.wait_for_function(DONE)
    assert plan(page)["length"] == value and plan(page)["tab"] == "sense"
    expect(page.get_by_label("Length scale", exact=True)).to_have_value(str(value))
    # The page has run it now, and its own number is the one that the curve has shown.
    answer = page.request.post(f"{address}run_lab/curves", data=plan(page)).json()
    assert f": {shown(page, answer['frames'][-1]['marks'][RMS])}" in said
    expect(page.locator("#sense-words")).to_contain_text(f"Now {shown(page, value, 3)}:")
    assert not asked
    # The keyboard does the same.
    page.locator("#sense-curve [data-value]").nth(5).focus()
    page.keyboard.press("Enter")
    page.wait_for_function(
        "(v) => JSON.parse(decodeURIComponent(location.hash.slice(1))).length !== v", arg=value
    )
    # The address brings all of it back.
    page.reload()
    ready(page)
    expect(page.locator("#tab-sense")).to_have_attribute("aria-selected", "true")
    expect(page.locator("#sense-setting")).to_have_value("length")


def test_runs_that_fail_are_shown_as_such(page, address):  # noqa: F811
    open_lab(page, address, "curves")
    by_hand(page, lambda body: None if body["length"] > 1 else 2 - body["length"])
    sweep(page, setting="length", outcome=outcome(RMS))
    lost = [value for value, said in page.evaluate(POINTS) if "no finite value" in said]
    kept = [value for value, said in page.evaluate(POINTS) if "no finite value" not in said]
    assert lost and min(lost) > 1 >= max(kept)
    # More values went to the limit than the even ones, which lie a factor of 1.4 apart.
    assert min(lost) / max(kept) < 1.2
    expect(page.locator("#sense-words")).to_contain_text("No finite value at")
    bar = page.locator("#setup [data-name=length] input[type=range]")
    assert "transparent" in bar.evaluate("(one) => one.style.getPropertyValue('--known')")


def test_the_bars_are_the_runs_with_other_seeds(page, address):  # noqa: F811
    open_lab(page, address, "curves")
    sweep(page, setting="noise", outcome=outcome(RMS), seeds="3")
    means, wide = [], []
    now = usual("curves", "gp")
    for value in (v for v, _ in page.evaluate(POINTS)):
        ends = []
        for k in range(3):
            body = now | {"noise": value, "seed": k, "data_seed": k, "last": True}
            answer = page.request.post(f"{address}run_lab/curves", data=body).json()
            ends.append(answer["frames"][0]["marks"][RMS])
        means.append(sum(ends) / 3)
        wide.append(max(ends) - min(ends))
    words = page.locator("#sense-words")
    expect(words).to_contain_text(f"moves by {shown(page, max(means) - min(means), 3)} over")
    expect(words).to_contain_text(f"up to {shown(page, max(wide), 3)} apart")


def test_it_stops_and_only_what_is_needed_runs(page, address):  # noqa: F811
    open_lab(page, address, "curves")
    asked, held = [], [True]

    def answer(route):
        asked.append(json.loads(route.request.post_data))
        if not held[0]:
            route.continue_()

    page.route("**/lab_numbers/*", answer)
    page.get_by_role("tab", name="Sensitivity").click()
    page.wait_for_timeout(500)
    # Two at once, and no more as long as nobody has answered them.
    assert len(asked) == 2
    page.get_by_role("button", name="Stop").click()
    page.wait_for_timeout(300)
    assert len(asked) == 2
    expect(page.locator("#sense-progress")).to_contain_text("of 14 runs")
    held[0] = False
    page.get_by_role("button", name="Continue").click()
    page.wait_for_function(DONE, timeout=60_000)
    # Nothing is asked for while another tab is open, and the colours go with their values.
    bar = page.locator("#setup [data-name=length] input[type=range]")
    assert "known" in bar.get_attribute("class")
    assert page.locator("#setup input.known").count() == 1
    page.get_by_role("tab", name="Every step").click()
    many = len(asked)
    page.get_by_label("Noise", exact=True).fill("0.4")
    page.get_by_label("Noise", exact=True).press("Enter")
    page.wait_for_function("decodeURIComponent(location.hash).includes('\"noise\":0.4')")
    ready(page)
    assert len(asked) == many and page.locator("#setup input.known").count() == 0


def test_values_are_spread_as_on_the_slider(page, address):  # noqa: F811
    open_lab(page, address, "curves")
    found = page.evaluate("""async () => {
      const { gridOf, coarseFirst, finer, beside, depthOf, goodSide, readOut } =
        await import('/js/core/sensitivity.js');
      const fine = { low: 0.01, high: 100, fine: true };
      const few = { low: 2, high: 7, whole: true }, even = { low: 0, high: 12 };
      const line = gridOf(even).map((x) => [x, x < 6 ? 0 : x - 6]);
      const all = [[0, 3], [4, 1], [9, null]].map(([step, a]) => ({ step, marks: { a } }));
      const frames = [...all, { step: 10, marks: {} }];
      const read = (when, step) => readOut(frames, { title: 'a', line: null, when }, step);
      return {
        fine: gridOf(fine), few: gridOf(few), order: coarseFirst(gridOf(even)),
        bend: finer(even, line, 2), beside: [beside(fine, 1), beside(few, 2), beside(even, 12)],
        depth: [depthOf([1, 3], 'low')(3), depthOf([1, 3], 'high')(3)],
        sides: ['error, in %', 'test accuracy, in %', 'flocks'].map((one) => goodSide(one)),
        read: [read('last'), read('shown', 5), read('low'), read('high')],
      };
    }""")
    ratios = [b / a for a, b in zip(found["fine"], found["fine"][1:], strict=False)]
    assert len(ratios) == 12 and ratios == pytest.approx([10 ** (4 / 12)] * 12, rel=0.02)
    assert found["few"] == [2, 3, 4, 5, 6, 7]
    assert sorted(found["order"]) == list(range(13)) and found["order"][:3] == [0, 12, 6]
    # The line has its corner at 6.
    assert sorted(found["bend"]) == [5.5, 6.5]
    assert found["beside"] == [[0.398, 2.51], [None, 3], [10.8, None]]
    assert found["depth"] == [0, 1] and found["sides"] == ["low", "high", None]
    # The run has lost its number at step 9, and nothing was measured at step 10.
    assert found["read"] == [None, 1, 1, 3]


def test_a_phone_shows_it_without_scrolling_sideways(browser, address):  # noqa: F811
    page = browser.new_page(  # noqa: F811
        viewport={"width": 390, "height": 844}, has_touch=True, is_mobile=True
    )
    page.add_init_script(SEEN)
    open_lab(page, address, "bandits")
    sweep(page)
    page.get_by_role("button", name="All settings").click()
    page.wait_for_function(DONE, timeout=60_000)
    assert page.evaluate("document.documentElement.scrollWidth") == 390
    page.close()
