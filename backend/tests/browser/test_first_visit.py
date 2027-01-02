"""What somebody meets who opens the page for the first time, often on a phone."""

import time

import pytest
from playwright.sync_api import expect
from test_page import address, alone, browser, ready, rest  # noqa: F401

PHONE = {"viewport": {"width": 390, "height": 760}, "has_touch": True, "is_mobile": True}
DESK = {"viewport": {"width": 1440, "height": 900}}


@pytest.fixture(params=[PHONE, DESK], ids=["phone", "desk"])
def visitor(browser, request):  # noqa: F811
    context = browser.new_context(**request.param)
    yield context
    context.close()


def finished(page):
    page.wait_for_function(
        "!document.body.hasAttribute('aria-busy')"
        " && document.querySelector('#numbers .run, #scores strong, #results td, #off td')"
    )


PAGES = ["race", "network", "maze", "compare-surfaces", "borders", "clusters", "diffusion", "gan"]
PAGES += ["attention", "playground", "physics"]
LABS = ["lab.html?page=curves", "lab.html?page=world"]


@pytest.mark.parametrize(
    ("path", "steps"),
    [("index.html", 6), *((f"{page}.html", 5) for page in PAGES), *((page, 5) for page in LABS)],
)
def test_the_tour_shows_every_part_it_speaks_of(visitor, address, path, steps):  # noqa: F811
    page = visitor.new_page()
    page.goto(alone(f"{address}{path}"))
    page.get_by_role("button", name="Start tour").click(timeout=30_000)
    card = page.get_by_role("dialog")
    for step in range(1, steps + 1):
        expect(card).to_contain_text(f"{step} of {steps}", timeout=30_000)
        page.wait_for_timeout(400)
        # A slow computer moves the page once more after that. Both places are read in one moment.
        found = page.wait_for_function(
            """() => {
                const [card, ring] = ["card", "ring"].map((id) =>
                    document.getElementById(id).getBoundingClientRect().toJSON());
                return ring.top >= -1 && ring.top < innerHeight - 40 && [card, ring];
            }"""
        )
        room, (box, ring) = page.viewport_size, found.json_value()
        assert box["x"] >= 0 and box["x"] + box["width"] <= room["width"]
        assert box["y"] >= 0 and box["y"] + box["height"] <= room["height"]
        # The upper end of the part is in sight and not under the card.
        assert -1 <= ring["y"] < room["height"] - 40
        assert ring["y"] + 40 <= box["y"] or ring["y"] >= box["y"] - 1 or room["width"] > 640
        card.get_by_role("button", name="Done" if step == steps else "Next").click()
    expect(card).to_have_count(0)


def test_the_way_leads_from_one_page_to_the_next(visitor, address):  # noqa: F811
    page = visitor.new_page()
    page.goto(f"{address}simulations.html")
    expect(page.locator("#way li")).to_have_count(10)
    page.wait_for_load_state("networkidle")  # the server does not like half a picture
    page.get_by_role("link", name="Introduction in ten steps").click()
    # Every page of the way comes with its own example, and at the end it is the turn of the lab.
    here, wide = page, page.viewport_size["width"]
    way = page.locator(".way")
    # Every example is opened once by somebody with a large window, the first three also on a phone.
    last = 10 if wide > 640 else 3
    for step in range(1, last + 1):
        # It stands there once the scripts of the next page have come, on a busy machine later.
        expect(way).to_contain_text(f"Step {step} of 10", timeout=20_000)
        idle = (
            "!document.body.hasAttribute('aria-busy') && document.querySelector('#example option')"
        )
        here.wait_for_function(idle)
        expect(here.get_by_role("dialog")).to_have_count(0)
        way.get_by_role("button").click()
        expect(here.locator("#example-text")).not_to_be_empty()
        here.wait_for_function(idle)
        assert here.evaluate("document.documentElement.scrollWidth") <= wide
        way.locator(".next").click()
    if last < 10:
        expect(way).to_contain_text("Step 4 of 10")
        page.goto(f"{address}simulations.html")
        expect(page.locator("#way .seen")).to_have_count(4)
        expect(page.locator("#go-on")).to_have_text("Continue with step 5")
    else:
        expect(page.locator("#index a").first).to_be_in_viewport()
    page.wait_for_load_state("networkidle")


def test_a_category_shows_its_pages_and_stands_in_the_address(visitor, address):  # noqa: F811
    page = visitor.new_page()
    page.goto(f"{address}simulations.html?view=pictures")
    links, cards = page.locator("#categories > a"), page.locator("#simulations .card:visible")
    every = cards.count()
    of_networks = page.locator("#simulations [data-category=neural-networks] .card").count()
    assert every > of_networks > 1
    expect(page.locator("#categories [aria-current]")).to_contain_text("All")
    # With the keyboard.
    links.filter(has_text="Neural networks").focus()
    page.keyboard.press("Enter")
    expect(page.locator("#categories [aria-current]")).to_contain_text("Neural networks")
    assert page.url.endswith("?category=neural-networks")
    expect(cards).to_have_count(of_networks)
    expect(page.locator("#way")).to_be_hidden()
    assert page.evaluate("document.documentElement.scrollWidth") <= page.viewport_size["width"]
    page.go_back()
    expect(cards).to_have_count(every)
    # A link leads to every category, and an unknown one to all pages.
    page.goto(f"{address}simulations.html?category=optimization")
    expect(page.locator("#simulations h3:visible")).to_have_text("Optimization")
    page.goto(f"{address}simulations.html?category=nothing")
    expect(page.locator("#index a[href*=html]:visible")).to_have_count(every)
    expect(cards).to_have_count(0)
    page.wait_for_load_state("networkidle")


def test_the_names_show_their_picture_and_lead_to_their_category(visitor, address):  # noqa: F811
    page = visitor.new_page()
    page.goto(f"{address}simulations.html")
    names, shown = page.locator("#index a[href*=html]"), page.locator("#shown")
    expect(names).to_have_count(page.locator("#simulations .card").count())
    names.filter(has_text="Clustering").first.focus()
    expect(shown).to_have_attribute("href", "clusters.html")
    expect(shown.locator("b")).to_have_text("Clustering")
    page.get_by_role("link", name="Pictures").click()
    expect(page.locator("#simulations .card:visible")).to_have_count(names.count())
    page.get_by_role("link", name="Names").click()
    page.locator("#index h3 a", has_text="Neural networks").click()
    assert page.url.endswith("?category=neural-networks")
    expect(page.locator("#index")).to_be_hidden()
    assert page.evaluate("document.documentElement.scrollWidth") <= page.viewport_size["width"]
    page.wait_for_load_state("networkidle")


def test_the_note_of_the_tour_comes_once_and_covers_nothing(visitor, address):  # noqa: F811
    page = visitor.new_page()
    page.goto(alone(f"{address}index.html"))
    note = page.locator("#tour-note")
    expect(note).to_contain_text("There is a tour of this page.")
    # The tour does not begin by itself, and the title stands below the note.
    expect(page.get_by_role("dialog")).to_have_count(0)
    box, title = note.bounding_box(), page.locator(".pages").bounding_box()
    assert box["y"] + box["height"] <= title["y"] + 1
    page.get_by_role("button", name="Close this note").click()
    expect(note).to_have_count(0)
    # Once is enough, also for the other pages.
    for path in ("race.html", "index.html"):
        page.goto("about:blank")
        page.goto(alone(f"{address}{path}"))
        finished(page)
        expect(note).to_have_count(0)
    page.get_by_role("button", name="Tour").click()
    expect(page.get_by_role("dialog")).to_contain_text("1 of 6")
    page.keyboard.press("Escape")
    expect(page.get_by_role("dialog")).to_have_count(0)


def test_a_link_to_settings_shows_them_without_a_tour(visitor, address):  # noqa: F811
    page = visitor.new_page()
    page.goto(alone(f"{address}index.html"))
    page.get_by_role("button", name="Close this note").click()
    link = page.url
    assert "#" in link
    page.evaluate("localStorage.clear()")
    page.goto("about:blank")
    page.goto(link)
    finished(page)
    expect(page.locator("#tour-note")).to_have_count(0)


@pytest.fixture
def phone(browser, address):  # noqa: F811
    context = browser.new_context(**PHONE)
    page = context.new_page()
    page.goto(alone(f"{address}index.html"))
    page.get_by_role("button", name="Close this note").tap()
    yield page
    context.close()


def test_a_phone_shows_first_what_this_is(phone):
    places = [
        phone.locator(part).first.bounding_box()["y"]
        for part in ("h1", ".pages", "#example", "#stage", "#record", "#facts", "fieldset")
    ]
    assert places == sorted(places)
    assert phone.evaluate("document.documentElement.scrollWidth") <= 390


def test_a_finger_finds_every_button(phone):
    for button in phone.locator("button:visible").all():
        # The moments above the bar only mark it on a phone: behind #more-time they have rows.
        if button.evaluate("(one) => getComputedStyle(one).pointerEvents") == "none":
            assert button.evaluate("(one) => one.matches('#marks .moment')")
            continue
        box = button.bounding_box()
        # The small signs are drawn narrower than the place around them that takes a finger.
        around = button.evaluate("(one) => parseFloat(getComputedStyle(one, '::before').width)")
        wide = (
            max(box["width"], around)
            if button.evaluate("(one) => one.matches('.info')")
            else box["width"]
        )
        assert box["height"] >= 40 and wide >= 40, button.inner_text()


def test_nothing_covers_the_ways_to_look(phone):
    places, player = (phone.locator(part).bounding_box() for part in ("#places", "#player"))
    assert places["y"] + places["height"] <= player["y"]


def test_two_taps_put_the_start_there(phone):
    before = phone.input_value("#start0")
    box = phone.locator("#surface").bounding_box()
    at = [{"x": box["x"] + box["width"] / 2, "y": box["y"] + box["height"] * 0.45}]
    finger, now = phone.context.new_cdp_session(phone), time.time()
    # The times are given, because a slow test machine would tap too slowly.
    for kind, points in [("Start", at), ("End", [])] * 2:
        now += 0.1
        finger.send(
            "Input.dispatchTouchEvent",
            {"type": f"touch{kind}", "touchPoints": points, "timestamp": now},
        )
    phone.wait_for_function("old => document.getElementById('start0').value !== old", arg=before)
    ready(phone)


def test_the_choice_of_epochs_leaves_the_tabs_free(phone):
    phone.select_option("#example", label="Batch size 1, 16 and 200")
    expect(phone.locator("#cost-by")).to_be_visible(timeout=30000)
    choice = phone.locator("#cost-by").bounding_box()
    for tab in phone.get_by_role("tab").all():
        box = tab.bounding_box()
        assert box["y"] + box["height"] <= choice["y"], tab.inner_text()


@pytest.mark.parametrize("path", ["index.html", "network.html"])
@pytest.mark.parametrize("size", [(360, 640), (390, 760), (412, 839)])
def test_a_phone_shows_the_names_of_all_axes(browser, address, size, path):  # noqa: F811
    width, height = size
    context = browser.new_context(**PHONE | {"viewport": {"width": width, "height": height}})
    page = context.new_page()
    page.goto(alone(f"{address}{path}"))
    page.get_by_role("button", name="Close this note").tap()
    finished(page)
    if path == "network.html":
        page.locator("#view label", has_text="Loss surface").tap()
    rest(page)
    # Every new picture brings new labels, and the page may still scroll. All is measured at once.
    places = page.evaluate(
        """() => ["#places", "#view", "#labels .axis"].map((parts) => {
            return [...document.querySelectorAll(parts)].map((part) => {
                const { top, bottom } = part.getBoundingClientRect();
                return [part.textContent, top, bottom];
            });
        })"""
    )
    [[_, end, _]], [[_, _, begin]], names = places
    assert len(names) == 3
    for name, top, bottom in names:
        assert begin <= top and bottom <= end, name
    context.close()


def test_old_curves_say_that_they_are_old(phone):
    problem = phone.locator("#fit-problem")
    expect(problem).to_have_text("")
    phone.route("**/predict", lambda route: route.fulfill(status=500, json={"error": "No."}))
    phone.locator("#back").tap()
    expect(problem).to_have_text("These curves are out of date. No.")
    phone.unroute("**/predict")
    phone.locator("#back").tap()
    expect(problem).to_have_text("")
