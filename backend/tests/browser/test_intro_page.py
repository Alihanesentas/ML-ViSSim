"""The introduction: six pages about one example, each with its screens and its words."""

import re

import pytest
from playwright.sync_api import expect
from test_descent_phone import swipe
from test_page import address, browser  # noqa: F401

DESKS = {"desk": (1440, 900), "low": (1180, 680)}
PHONES = {"tablet": (820, 1100), "phone": (390, 760), "small": (360, 640), "side": (844, 390)}
SIZES = DESKS | PHONES


def open_intro(browser, address, size, motion="reduce"):  # noqa: F811
    touch = size in PHONES.values()
    context = browser.new_context(
        viewport=dict(zip(("width", "height"), size, strict=True)),
        is_mobile=touch,
        has_touch=touch,
        reduced_motion=motion,
    )
    page = context.new_page()
    page.problems = []
    page.on("pageerror", lambda error: page.problems.append(str(error)))
    page.goto(f"{address}intro.html")
    expect(page.locator("body")).to_have_attribute("data-ready", "")
    return page


@pytest.fixture
def open_at(browser, address):  # noqa: F811
    pages = []

    def at(size, motion="reduce"):
        pages.append(open_intro(browser, address, SIZES[size], motion))
        return pages[-1]

    yield at
    for page in pages:
        assert not page.problems
        page.context.close()


def rests(page, part):
    """Waits until the page of a part stands still."""
    expect(page.locator("body")).to_have_attribute("data-part", str(part + 1))
    page.wait_for_function(
        """(k) => {
            const track = document.getElementById("pages");
            return Math.abs(track.children[k].offsetTop - track.scrollTop) < 1;
        }""",
        arg=part,
    )


def go(page, part):
    page.evaluate("(k) => document.querySelectorAll('#names button')[k].click()", part)
    rests(page, part)


@pytest.mark.parametrize("size", SIZES)
def test_every_part_fits_the_window(open_at, size):
    page = open_at(size)
    for part in range(6):
        if part:
            page.locator("#next").click()
        rests(page, part)
        section = page.locator("#pages > section").nth(part)
        found = section.evaluate(
            """(one) => {
                const tall = [...one.querySelectorAll(".words, .screen .body:not(#table *)")];
                const boxes = [".desk", ".words"].map((name) => one.querySelector(name));
                return {
                    cut: tall.filter((e) => e.scrollHeight > e.clientHeight + 1).length,
                    boxes: boxes.map((box) => box.getBoundingClientRect().toJSON()),
                    wide: document.documentElement.scrollWidth - innerWidth,
                };
            }"""
        )
        assert found["cut"] == 0 and found["wide"] <= 0, part
        desk, words = found["boxes"]
        assert desk["bottom"] <= words["top"] + 1 or words["right"] <= desk["left"] + 1
    expect(page.locator("#next")).to_be_disabled()


@pytest.mark.parametrize("size", PHONES)
def test_a_swipe_moves_screens_and_words_together(open_at, size):
    page = open_at(size)
    tall = page.viewport_size["height"]
    places = """(k) => [".desk", ".words"].map((name) => Math.round(document.querySelectorAll(
        "#pages > section")[k].querySelector(name).getBoundingClientRect().top))"""
    for part in range(1, 6):
        before = page.evaluate(places, part - 1)
        swipe(page, tall * 0.6)
        rests(page, part)
        after = page.evaluate(places, part - 1)
        assert after[0] - before[0] == after[1] - before[1] < -tall / 2
    swipe(page, -tall * 0.6)
    rests(page, 4)


def test_the_wheel_and_the_keys_turn_one_page(open_at):
    page = open_at("desk")
    page.mouse.move(900, 400)
    # One turn of the hand sends many events, and all of them are one page.
    for _ in range(6):
        page.mouse.wheel(0, 60)
    rests(page, 1)
    page.wait_for_timeout(700)
    page.mouse.wheel(0, 100)
    rests(page, 2)
    page.keyboard.press("PageDown")
    rests(page, 3)
    # Inside a choice the arrow keys choose.
    page.locator("input[value=clean]").focus()
    page.keyboard.press("ArrowRight")
    expect(page.locator("input[value=outliers]")).to_be_checked()
    rests(page, 3)
    page.locator("#names").get_by_role("button", name="Overview").click()
    rests(page, 0)
    expect(page.locator("#back")).to_be_disabled()


def test_every_screen_follows_a_choice(open_at):
    page = open_at("desk")
    go(page, 3)
    drawn = """() => [...document.querySelectorAll("#along svg, #loss svg, #values .body")]
        .map((one) => one.innerHTML)"""
    seen = [page.evaluate(drawn)]
    for choice in ("outliers", "shifted", "absolute", "line"):
        page.locator(f"input[value={choice}] + span").click()
        expect(page.locator(".bench output")).to_have_text("Step 60 of 60")
        seen.append(page.evaluate(drawn))
        assert all(a != b for a, b in zip(seen[-2], seen[-1], strict=True)), choice
    expect(page.locator("#values .now")).to_contain_text("x")


def test_the_page_calculates_as_the_lab_does(open_at):
    far = open_at("desk").evaluate(
        """async () => {
            const { COSTS, MODELS } = await import("/js/intro/screens.js");
            const data = await (await fetch("/assets/intro/sine.json")).json();
            let most = 0;
            for (const [name, run] of Object.entries(data.bench)) {
                const [kind, model, cost] = name.split(" "), w = run.path.at(-1);
                for (const [part, list] of [["t", run.cost], ["v", run.valid]]) {
                    const all = data.x.flatMap((x, k) => data.parts[k] !== part ? [] :
                        [COSTS[cost](MODELS[model].predict(w, x) - data.y[kind][k])]);
                    const mean = all.reduce((a, b) => a + b, 0) / all.length;
                    most = Math.max(most, Math.abs(mean - list.at(-1)));
                }
            }
            return most;
        }"""
    )
    assert far < 2e-3


def test_the_equation_is_added_and_taken_away(open_at):
    page = open_at("phone")
    go(page, 2)
    formula, numbers = page.locator("#formulas"), page.locator("#math")
    expect(formula).to_contain_text("2.89")
    expect(numbers).to_contain_text("Equation")
    page.locator(".tick").tap()
    expect(formula.locator(".law").first).to_be_hidden()
    expect(numbers).not_to_contain_text("Equation")


@pytest.mark.parametrize("size", ["desk", "phone"])
def test_a_run_plays_when_its_page_arrives(open_at, size):
    page = open_at(size, "no-preference")
    bar = page.locator("#pages > section").nth(0).locator("output")
    expect(bar).not_to_have_text("Step 0 of 120")
    go(page, 3)
    bench = page.locator(".bench")
    expect(bench.locator("output")).to_have_text("Step 60 of 60", timeout=30000)
    bench.locator(".player input").fill("0")
    expect(page.locator("#loss header p")).to_contain_text("train 1.86")
    bench.get_by_role("button", name="Play").click()
    expect(bench.get_by_role("button", name="Pause")).to_be_visible()


def test_the_bare_address_leads_there_once(browser, address):  # noqa: F811
    page = browser.new_context().new_page()
    page.goto(address)
    expect(page).to_have_url(re.compile("intro.html$"))
    expect(page.locator("body")).to_have_attribute("data-part", "1")
    page.goto(address)
    expect(page).to_have_url(re.compile(r"/playground\.html(#.*)?$"))
    page.wait_for_function("!document.body.hasAttribute('aria-busy')")
    page.context.close()
