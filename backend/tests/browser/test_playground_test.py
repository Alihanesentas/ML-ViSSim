"""The test of a typed-in model against ready ones, in a real browser."""

import json
import re
from urllib.parse import quote

import pytest
from playwright.sync_api import expect
from test_page import address, browser, opened  # noqa: F401
from test_playground_page import settle, write

SLOW = 60_000
WITHOUT = ["ridge", "polynomial", "neighbours", "forest", "vectors", "network"]
WAVE = {
    "formula": "a * exp(-b * x) * sin(c * x + d)",
    "loss": "(p - y)^2 / 2",
    "weights": {"a": 1, "b": 0.1, "c": 1.7, "d": 0},
    "walkers": [{"algorithm": "LBFGS", "settings": {}}],
    "steps": 60,
    "mode": "test",
    "test": {"rounds": 2, "without": WITHOUT},
    "data": {
        "formula": "2 exp(-0.3 x) sin(2 x + 0.5)",
        "columns": [{"name": "x", "low": 0, "high": 8}],
        "rows": 200,
        "noise": 0.12,
        "seed": 3,
    },
}


def plan(**changes):
    return "#" + quote(json.dumps(WAVE | changes))


@pytest.fixture
def lab(browser, address):  # noqa: F811
    with opened(browser, f"{address}playground.html{plan()}") as page:
        expect(page.locator("#run-test")).to_be_enabled(timeout=SLOW)
        yield page


def finished(page):
    page.click("#run-test")
    expect(page.locator("#run-test")).to_have_text("Run it again", timeout=SLOW)


def watched(page):
    page.locator("[name=view][value=watch]").evaluate("radio => radio.click()")
    for one in ("#watch-own", "#watch-rival"):
        expect(page.locator(f"{one} .sums")).to_contain_text("on new ones", timeout=SLOW)


def test_the_right_law_beats_the_ready_models(lab):
    assert "10 splits: learned from 160 rows, tested on 40" in lab.inner_text("#test-plan")
    assert lab.locator("[name=view][value=watch]").is_disabled()
    finished(lab)
    said = lab.inner_text("#verdict")
    assert re.match(r"Yours has the lowest error|Your model is better than all others", said)
    entries = lab.locator(".entry")
    assert entries.count() == 5 and "Your model" in entries.first.inner_text()
    assert entries.first.locator("circle").count() == 10
    assert entries.filter(has_text="worse than yours").count() >= 3
    assert lab.locator("#split-bars rect").count() == 10
    # Another model beside it, and the details below follow.
    lab.click("[data-model=linear]")
    assert "Linear regression" in lab.inner_text("#two-runs")
    assert "linear regression minus yours" in lab.inner_text("#splits-text")
    for tab, found, least in (("places", "path", 2), ("missed", "tbody tr", 30), ("all", "td", 40)):
        lab.click(f"#tab-{tab}")
        assert lab.locator(f"#panel-{tab} {found}").count() >= least
    assert lab.locator("#all-numbers tbody tr").count() == 5
    # Every control says what it is.
    assert not lab.evaluate("import('/js/core/help.js').then((help) => help.missing())")


def test_both_are_seen_learning_step_by_step(lab):
    finished(lab)
    lab.click("[data-model=boosting]")
    watched(lab)
    assert "60 of 60" in lab.inner_text("#watch-own .at")
    assert "of 100 trees" in lab.inner_text("#watch-rival .at")
    end = lab.locator("#own-curve path").first.get_attribute("d")
    lab.locator("#watch-time").evaluate(
        "t => { t.value = 0; t.dispatchEvent(new Event('input')); }"
    )
    assert "step 0 of" in lab.inner_text("#watch-own .at")
    assert lab.locator("#own-curve path").first.get_attribute("d") != end
    lab.click("#watch-play")
    expect(lab.locator("#watch-time")).to_have_value("39", timeout=SLOW)
    expect(lab.locator("#watch-play")).to_have_text("Play")
    assert lab.locator("#own-curve path").first.get_attribute("d") == end
    # What is solved at once has no way to show.
    lab.locator("[name=view][value=errors]").evaluate("radio => radio.click()")
    lab.click("[data-model=linear]")
    watched(lab)
    assert "one step" in lab.inner_text("#watch-rival .at")
    assert lab.locator("#rival-course").is_hidden() and lab.locator("#own-course").is_visible()


def test_a_test_that_is_stopped_has_no_result(lab):
    lab.click("#run-test")
    expect(lab.locator("#test-plan")).to_contain_text(re.compile("Split [2-9]"), timeout=SLOW)
    lab.click("#run-test")
    assert re.match(r"Stopped after \d of 10 splits", lab.inner_text("#verdict"))
    assert lab.locator("[name=view][value=watch]").is_disabled()


def test_a_result_stays_until_the_model_is_another(lab):
    finished(lab)
    said = lab.inner_text("#verdict")
    lab.locator("[name=mode][value=build]").evaluate("radio => radio.click()")
    expect(lab.locator("#stage")).to_be_visible()
    assert lab.locator("#test-stage").is_hidden()
    lab.locator("[name=mode][value=test]").evaluate("radio => radio.click()")
    assert lab.inner_text("#verdict") == said
    lab.locator("[name=mode][value=build]").evaluate("radio => radio.click()")
    write(lab, "a + b*x")
    lab.locator("[name=mode][value=test]").evaluate("radio => radio.click()")
    expect(lab.locator("#verdict")).to_have_text("Not tested yet.")
    expect(lab.locator("#run-test")).to_be_enabled(timeout=SLOW)
    finished(lab)
    assert "model 2 on these rows" in lab.inner_text("#test-notes")


def test_a_model_that_has_not_arrived_can_learn_in_another_way(browser, address):  # noqa: F811
    line = {"formula": "a + b*x", "weights": {"a": 0, "b": 0}, "steps": 20}
    data = WAVE["data"] | {"formula": "40 + 3 x"}
    way = {"walkers": [{"algorithm": "Adam", "settings": {}}]}
    with opened(browser, f"{address}playground.html{plan(**line, **way, data=data)}") as page:
        expect(page.locator("#run-test")).to_be_enabled(timeout=SLOW)
        finished(page)
        assert "still falling" in page.inner_text("#test-notes")
        page.click("#test-notes button")
        expect(page.locator("#verdict")).to_have_text("Not tested yet.")
        settle(page)
        expect(page.locator("#run-test")).to_be_enabled(timeout=SLOW)
        finished(page)
        assert "L-BFGS" in page.inner_text("#two-runs")
        assert "still falling" not in page.inner_text("#test-notes")
        # A straight line, learned in both ways, ends at the same place.
        page.click("[data-model=linear]")
        assert "no clear difference" in page.inner_text("[data-model=linear]")


@pytest.mark.parametrize("width", [390, 900, 1280])
def test_the_test_fits_on_every_screen(browser, address, width):  # noqa: F811
    size = {"width": width, "height": 900}
    with opened(browser, f"{address}playground.html{plan()}", viewport=size) as page:
        expect(page.locator("#run-test")).to_be_enabled(timeout=SLOW)
        finished(page)
        for view in ("errors", "watch"):
            if view == "watch":
                watched(page)
            wide = "[...document.querySelectorAll('main *')].filter((one) => !one.closest('.scroll') && one.getBoundingClientRect().right > innerWidth + 1).map((one) => one.tagName + '#' + one.id + '.' + one.className + ' ' + one.getBoundingClientRect().right).slice(0, 12)"
            assert page.evaluate("document.documentElement.scrollWidth") <= width, (view, page.evaluate(wide))
            names = ("#test-stage", "#test-facts", "#test-record")
            boxes = [page.locator(name).bounding_box() for name in names]
            stage, facts, record = boxes
            assert stage["y"] + stage["height"] <= record["y"]
            beside = facts["x"] >= stage["x"] + stage["width"]
            assert beside or facts["y"] >= stage["y"] + stage["height"]
