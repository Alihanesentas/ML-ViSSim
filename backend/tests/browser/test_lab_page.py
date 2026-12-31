"""The page of all labs, and the list that leads to every page."""

import json
from urllib.parse import quote, unquote

import pytest
from playwright.sync_api import expect
from test_film import saved
from test_page import SEEN, address, alone, browser, stop  # noqa: F401

from labs import LABS


@pytest.fixture
def page(browser):  # noqa: F811
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    page.add_init_script(SEEN)
    problems = []
    page.on("pageerror", lambda error: problems.append(str(error)))
    yield page
    page.close()
    assert not problems


def ready(page):
    """Waits for the numbers, stops the playback and goes to the last step."""
    page.wait_for_function(
        "!document.body.hasAttribute('aria-busy') && document.querySelector('#scores strong')"
    )
    stop(page)
    to_part(page, 1)


def to_part(page, part):
    page.evaluate(
        "(part) => { const t = document.querySelector('#time'); t.step = 1;"
        "t.value = Math.round(t.max * part); t.dispatchEvent(new Event('input')); }",
        part,
    )


def open_lab(page, address, lab, **settings):  # noqa: F811
    wanted = f"#{quote(json.dumps(settings))}" if settings else ""
    page.goto(alone(f"{address}lab.html?page={lab}{wanted}"))
    ready(page)


def plan(page):
    return json.loads(unquote(page.url.split("#")[1]))


def coloured(page):
    """How many different colours the picture has."""
    return page.evaluate(
        """() => { const c = document.querySelector('#plane');
        const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data, seen = new Set();
        const round = (i) => d[i] >> 4;
        for (let i = 0; i < d.length; i += 16) seen.add([0, 1, 2].map((k) => round(i + k)).join());
        return seen.size; }"""
    )


@pytest.mark.parametrize("lab", LABS)
def test_every_method_shows_the_numbers_of_the_backend(page, address, lab):  # noqa: F811
    open_lab(page, address, lab)
    expect(page.locator(".pages > details > summary")).to_contain_text(LABS[lab].title)
    assert page.title() == f"{LABS[lab].title} – ML-ViSSim"
    for name, method in LABS[lab].methods.items():
        page.select_option("#method", name)
        page.wait_for_function(
            '(name) => decodeURIComponent(location.hash).includes(`"method":"${name}"`)', arg=name
        )
        ready(page)
        expect(page.locator("#method-text")).to_have_text(method.about)
        answer = page.request.post(f"{address}run_lab/{lab}", data=plan(page)).json()
        for part in (0, 1):
            to_part(page, part)
            frame = answer["frames"][-part]
            shown = page.locator("#scores strong").all_inner_texts()
            assert shown == [value for value, _ in frame["scores"]]
            expect(page.locator("#say")).to_have_text(frame["say"])
        assert coloured(page) > 8
        charts = {name for frame in answer["frames"] for name in frame["marks"]}
        assert page.locator("#charts svg").count() == len(charts)
        expect(page.locator("#message")).to_be_empty()


@pytest.mark.parametrize("lab", LABS)
def test_all_methods_next_to_each_other(page, address, lab):  # noqa: F811
    open_lab(page, address, lab)
    page.get_by_role("tab", name="All methods").click()
    cards = page.locator("#ends button")
    expect(cards).to_have_count(len(LABS[lab].methods), timeout=40_000)
    last = list(LABS[lab].methods)[-1]
    cards.last.click()
    expect(page.locator("#method")).to_have_value(last)
    expect(cards.last).to_have_attribute("aria-pressed", "true")
    ready(page)


def test_a_line_says_what_the_colours_mean(page, address):  # noqa: F811
    open_lab(page, address, "swarms")
    signs = page.locator("#key li")
    expect(signs.filter(has_text="low cost")).to_be_visible()
    open_lab(page, address, "curves")
    expect(signs.filter(has_text="true function")).to_be_visible()
    # Only one method of this lab draws a tube, so only then is there a word about it.
    expect(signs.filter(has_text="tube")).to_have_count(0)
    page.select_option("#method", "tube")
    expect(signs.filter(has_text="tube")).not_to_have_count(0)


def test_a_click_adds_a_point_and_another_takes_it_away(page, address):  # noqa: F811
    open_lab(page, address, "curves")
    box = page.locator("#plane").bounding_box()
    at = box["x"] + 0.6 * box["width"], box["y"] + 0.3 * box["height"]
    page.mouse.click(*at)
    expect(page.locator("#clear")).to_have_text("Remove my point")
    ready(page)
    expect(page.locator("#about")).to_contain_text("26 of 26")
    page.reload()
    ready(page)
    assert len(plan(page)["added"]) == 1
    page.mouse.click(*at)
    expect(page.locator("#clear")).to_be_hidden()
    page.locator("#plane").focus()
    page.keyboard.press("ArrowRight")
    page.keyboard.press("Enter")
    expect(page.locator("#clear")).to_have_text("Remove my point")


def test_a_click_chooses_where_to_measure(page, address):  # noqa: F811
    open_lab(page, address, "doubt")
    box = page.locator("#plane").bounding_box()
    page.mouse.click(box["x"] + 0.4 * box["width"], box["y"] + 0.4 * box["height"])
    expect(page.locator("#about")).to_contain_text("With as many adaptively chosen points")
    assert page.evaluate("document.querySelector('#time').max") == "1"


def test_a_push_is_drawn_and_answered(page, address):  # noqa: F811
    open_lab(page, address, "operator")
    first = page.locator("#scores strong").all_inner_texts()
    box = page.locator("#plane").bounding_box()
    across, down = box["x"] + 0.2 * box["width"], box["y"] + 0.62 * box["height"]
    page.mouse.move(across, down)
    page.mouse.down()
    page.mouse.move(across + 0.2 * box["width"], down + 0.15 * box["height"], steps=4)
    page.mouse.move(across + 0.5 * box["width"], down, steps=4)
    page.mouse.up()
    expect(page.locator("#clear")).to_have_text("Remove my drawing")
    ready(page)
    drawn = plan(page)["added"]
    assert len(drawn) > 15 and all(-3 <= y <= 3 for _x, y in drawn)
    assert [x for x, _y in drawn] == sorted(x for x, _y in drawn)
    then = page.locator("#scores strong").all_inner_texts()
    # Another error for this push, and the same for all others: nothing was trained again.
    assert then[0] != first[0] and then[1] == first[1]
    page.locator("#clear").click()
    expect(page.locator("#clear")).to_be_hidden()


def test_an_example_brings_its_settings_and_its_text(page, address):  # noqa: F811
    open_lab(page, address, "patterns")
    page.get_by_label("Examples").select_option(label="Over capacity")
    expect(page.locator("#example-text")).to_contain_text("Eight patterns are too many")
    expect(page.get_by_label("Patterns to store", exact=True)).to_have_value("8")
    page.wait_for_function("decodeURIComponent(location.hash).includes('\"count\":8')")
    ready(page)
    expect(page.locator("#say")).to_contain_text("not a stored pattern")


def test_a_slider_changes_the_solution_without_training(page, address):  # noqa: F811
    open_lab(page, address, "family")
    first = page.locator("#scores strong").all_inner_texts()
    page.get_by_label("Coefficient k", exact=True).fill("1.5")
    page.get_by_label("Coefficient k", exact=True).press("Enter")
    page.wait_for_function("decodeURIComponent(location.hash).includes('\"k\":1.5')")
    ready(page)
    then = page.locator("#scores strong").all_inner_texts()
    # Another error for this k, and the same average: the network is still the same one.
    assert then[0] != first[0] and then[1] == first[1]
    expect(page.locator("#about")).to_contain_text("Training steps for this k alone")


def test_a_table_of_ones_own_gives_its_law(page, address):  # noqa: F811
    open_lab(page, address, "law", method="weak", power=2)
    lines = [
        "t,rabbits",
        *(f"{t / 10},{1 / (1 + 9 * 2.718281828 ** (-t / 10)):.6f}" for t in range(80)),
    ]
    page.set_input_files(
        "#file", {"name": "own.csv", "mimeType": "text/csv", "buffer": "\n".join(lines).encode()}
    )
    expect(page.locator("#about")).to_contain_text("rabbits′")
    ready(page)
    expect(page.locator("#say")).to_contain_text("Result: rabbits′ = rabbits − rabbits².")
    expect(page.locator("#file-note")).to_have_text("own.csv")
    # It stays here: not even the address speaks of it.
    assert "#" not in page.url
    page.get_by_role("tab", name="All methods").click()
    expect(page.locator("#ends button")).to_have_count(2)
    expect(page.locator("#ends button").first).to_contain_text("terms left")
    page.get_by_role("button", name="Back to the list").click()
    expect(page.locator("#about")).to_contain_text("True")
    assert '"method":"weak"' in unquote(page.url)


def test_the_list_leads_to_every_page(page, address):  # noqa: F811
    open_lab(page, address, "curves")
    links = page.locator(".pages a")
    expect(links.first).to_be_hidden()
    page.locator(".pages > details > summary").click()
    expect(links.first).to_be_visible()
    expect(page.locator(".pages [aria-current]")).to_have_text("Regression and uncertainty")
    wanted = links.evaluate_all("(all) => all.map((a) => a.href)")
    assert len(wanted) == len(set(wanted)) >= 22
    for lab in LABS:
        assert f"{address}lab.html?page={lab}" in wanted
    assert all(page.request.get(link).ok for link in wanted)
    page.keyboard.press("Escape")
    expect(links.first).to_be_hidden()
    page.locator(".pages > details > summary").click()
    page.locator(".pages details summary", has_text="Reinforcement learning").click()
    links.get_by_text("Multi-armed bandits").click()
    # The lab opens it, as large as the window.
    expect(page.locator("#screens .full h2")).to_have_text("Multi-armed bandits")


def test_a_lab_is_saved_as_a_video(page, address):  # noqa: F811
    open_lab(page, address, "nearness", method="spectral")
    page.select_option("#speed", "3")
    _, video = saved(page, page.locator("#film").click)
    assert video["seconds"] > 1


@pytest.mark.parametrize(
    "lab",
    [
        "digits",
        "world",
        "dimensions",
        "astray",
        "family",
        "law",
        "energy",
        "flow",
        "balance",
        "doubt",
        "operator",
        "chaos",
        "twice",
        "offspring",
        "ants",
        "swarms",
        "zoo",
        "genes",
        "together",
        "formula",
        "growing",
        "front",
        "newness",
        "arms",
        "rules",
        "forgetting",
        "fooled",
        "pruning",
        "sampling",
        "quick",
        "asking",
        "alike",
        "teacher",
    ],
)
def test_a_phone_shows_a_lab_without_scrolling_sideways(browser, address, lab):  # noqa: F811
    page = browser.new_page(viewport={"width": 390, "height": 844}, has_touch=True, is_mobile=True)
    page.add_init_script(SEEN)
    open_lab(page, address, lab)
    for tab in ("All methods", "Every step"):
        page.get_by_role("tab", name=tab).tap()
        assert page.evaluate("document.documentElement.scrollWidth") == 390
    page.locator(".pages > details > summary").tap()
    expect(page.locator(".pages a").first).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth") == 390
    page.close()
