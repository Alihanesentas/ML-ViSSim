"""The introduction on a phone: a swipe moves the picture and its words together."""

import re

import pytest
from playwright.sync_api import expect
from test_page import address, browser  # noqa: F401

SIZES = {"phone": (390, 760), "small": (360, 640), "side": (844, 390)}
PLACES = """(k) => {
    const part = document.querySelectorAll("article section")[k];
    const top = (one) => Math.round(part.querySelector(one).getBoundingClientRect().top);
    return [top(".frame"), top("h1, h2")];
}"""


def open_intro(browser, address, size, motion="reduce"):  # noqa: F811
    width, height = size
    context = browser.new_context(
        viewport={"width": width, "height": height},
        is_mobile=True,
        has_touch=True,
        reduced_motion=motion,
    )
    page = context.new_page()
    page.problems = []
    page.on("pageerror", lambda error: page.problems.append(str(error)))
    page.goto(f"{address}intro.html")
    expect(page.locator("body")).to_have_attribute("data-part", "1")
    return page


@pytest.fixture(params=SIZES.values(), ids=SIZES)
def intro(browser, address, request):  # noqa: F811
    page = open_intro(browser, address, request.param)
    yield page
    page.context.close()
    assert not page.problems


def swipe(page, far):
    """A finger that moves up by so many pixels, or down if there are fewer than none."""
    size, session = page.viewport_size, page.context.new_cdp_session(page)
    x, y = size["width"] * 0.8, size["height"] * (0.75 if far > 0 else 0.3)

    def finger(kind, *points):
        places = [{"x": x, "y": at} for at in points]
        session.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": places})

    finger("touchStart", y)
    for step in range(1, 13):
        finger("touchMove", y - far * step / 12)
        page.wait_for_timeout(16)
    finger("touchEnd")
    session.detach()


def rests(page, part):
    """Waits until the page of a part stands still."""
    page.wait_for_function(
        """(k) => {
            const track = document.querySelector("article");
            return Math.abs(track.children[k].offsetTop - track.scrollTop) < 1;
        }""",
        arg=part,
    )


def test_a_swipe_moves_picture_and_words_together(intro):
    parts, tall = intro.locator("article section").count(), intro.viewport_size["height"]
    for part in range(1, parts):
        frame, title = intro.evaluate(PLACES, part - 1)
        swipe(intro, tall * 0.4)
        expect(intro.locator("body")).to_have_attribute("data-part", str(part + 1))
        rests(intro, part)
        after = intro.evaluate(PLACES, part - 1)
        assert after[0] - frame == after[1] - title < -tall / 2, part
    swipe(intro, -tall * 0.4)
    expect(intro.locator("body")).to_have_attribute("data-part", str(parts - 1))


def test_every_part_fits_the_window(intro):
    for part in range(intro.locator("article section").count()):
        if part:
            intro.locator("#next").tap()
        rests(intro, part)
        words = intro.locator("article section").nth(part)
        expect(words.locator("h1, h2")).to_be_in_viewport(ratio=1)
        assert intro.evaluate("document.documentElement.scrollWidth <= innerWidth")
        # Nothing lies over anything else.
        boxes = words.evaluate(
            """(one) => [...one.children].filter((child) => child.offsetHeight)
                .map((child) => child.getBoundingClientRect().toJSON())"""
        )
        for k, a in enumerate(boxes):
            for b in boxes[k + 1 :]:
                apart = a["bottom"] <= b["top"] + 1 or b["bottom"] <= a["top"] + 1
                assert apart or a["right"] <= b["left"] + 1 or b["right"] <= a["left"] + 1
    expect(intro.locator("#next")).to_be_disabled()


def test_every_surface_is_drawn_before_its_page_comes(intro):
    intro.wait_for_function(
        """() => [...document.querySelectorAll(".frame > canvas")].every((canvas) => {
            const { width, height } = canvas, seen = new Set();
            const { data } = canvas.getContext("2d").getImageData(0, 0, width, height);
            for (let k = 0; k < data.length; k += 4 * 97) seen.add(data.slice(k, k + 3).join());
            return seen.size > 100;
        })"""
    )
    surfaces = intro.locator(".frame > canvas").count()
    expect(intro.locator(".frame .labels .mark")).to_have_count(surfaces)


def test_a_walk_plays_when_its_page_arrives(browser, address):  # noqa: F811
    page = open_intro(browser, address, SIZES["phone"], "no-preference")
    walk = page.locator("article section").nth(4)
    walk.evaluate("(one) => one.parentElement.scrollTo(0, one.offsetTop)")
    first = float(page.locator("#walked").inner_text())
    expect(walk.locator("output")).to_have_text("40 of 40", timeout=30000)
    assert float(page.locator("#walked").inner_text()) < first / 20
    # The bar goes back, and the play button begins again.
    walk.locator("input").fill("0")
    expect(page.locator("#steps")).to_have_text("0 steps")
    walk.get_by_role("button", name="Play").tap()
    expect(walk.get_by_role("button", name="Pause")).to_be_visible()
    assert not page.problems
    page.context.close()


def test_every_topic_names_its_simulations(intro):
    pages = intro.evaluate("import('/js/core/pages.js').then(({ PAGES }) => PAGES)")
    seen = []
    for _ in range(8):
        intro.locator("#next").tap()
        intro.wait_for_timeout(50)
    expect(intro.locator("body")).to_have_attribute("data-part", "9")
    for topic, simulations in pages.items():
        intro.locator(".topics-row").get_by_role("button", name=topic, exact=True).tap()
        shown = intro.locator("section").nth(8).locator(".shelf img")
        expect(shown).to_have_count(len(simulations))
        seen += [link.get_attribute("href") for link in intro.locator("#titles a").all()]
    assert seen == [href for simulations in pages.values() for href, *_ in simulations]
    labs = sum(href.startswith("lab.html") for href in seen)
    expect(intro.locator("section").nth(9).locator(".shelf .on")).to_have_count(labs)


def test_a_wide_window_keeps_the_picture_beside_the_words(browser, address):  # noqa: F811
    page = browser.new_page(viewport={"width": 1280, "height": 800})
    page.goto(f"{address}intro.html")
    expect(page.locator("#ruler button").first).to_be_visible()
    expect(page.locator("#turn")).to_be_hidden()
    expect(page.locator("#caption")).to_have_text(re.compile("^Figure 1"))
    page.close()
