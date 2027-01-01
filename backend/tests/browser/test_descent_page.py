"""Gradient descent, step by step: whoever scrolls sees a line learn, and all of it is worked out on the page."""

import re

import pytest
from playwright.sync_api import expect
from test_page import address, browser  # noqa: F401

# For a phone, see test_descent_phone.py.
SIZES = {"desk": (1440, 900), "tablet": (820, 1100)}


@pytest.fixture(params=SIZES.values(), ids=SIZES)
def story(browser, address, request):  # noqa: F811
    width, height = request.param
    page = browser.new_page(viewport={"width": width, "height": height}, reduced_motion="reduce")
    problems = []
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.goto(f"{address}gradient-descent.html")
    yield page
    page.close()
    assert not problems


def go(page, part, way=0.0):
    """Scroll to a part of the page, and `way` through it."""
    page.evaluate(
        """([part, way]) => {
            const { offsetTop, offsetHeight } = document.querySelectorAll("section")[part];
            scrollTo(0, offsetTop + way * (offsetHeight - innerHeight));
        }""",
        [part, way],
    )
    expect(page.locator("body")).to_have_attribute("data-part", str(part + 1))


def test_every_part_is_in_sight_and_nothing_sticks_out(story):
    for part in range(story.locator("section").count()):
        go(story, part)
        expect(story.locator("section").nth(part).locator("h1, h2")).to_be_in_viewport(ratio=1)
        assert story.evaluate("document.documentElement.scrollWidth <= innerWidth")


def test_scrolling_walks_down_and_up_again(story):
    cost, line = story.locator("#walked"), story.locator("#fit .model")
    go(story, 4)
    expect(story.locator("#steps")).to_have_text("0 steps")
    first, lay = float(cost.inner_text()), line.get_attribute("y1")
    go(story, 4, 0.95)
    expect(story.locator("#steps")).to_have_text("40 steps")
    assert float(cost.inner_text()) < first / 20
    assert line.get_attribute("y1") != lay
    go(story, 4)
    expect(cost).to_have_text(str(first))


def test_what_the_words_say_is_worked_out(story):
    found = story.evaluate(
        """async () => {
            const { BEST, POINTS, RULES, costOf, walk } = await import("/js/descent/learn.js");
            const last = (rule) => walk(rule, [-1.6, 3], 40).cost;
            return { points: POINTS, best: BEST, cost: costOf(BEST), start: costOf([-1.6, 3]),
                small: last(RULES.descent(0.004)), good: last(RULES.descent(0.1)),
                big: last(RULES.descent(0.34)), long: walk(RULES.descent(0.1), [-1.6, 3], 2000),
                adam: last(RULES.adam(0.25)), momentum: last(RULES.momentum(0.03)),
                descent: last(RULES.descent(0.03)) };
        }"""
    )
    # The walk ends at the pair that the formula gives.
    assert [found["long"]["w0"][-1], found["long"]["w1"][-1]] == pytest.approx(found["best"])
    assert found["small"][-1] > found["start"] / 2 and found["good"][-1] < 1.5 * found["cost"]
    # A step that is too big goes down at first, and climbs again.
    assert min(found["big"]) < found["big"][-1]
    assert max(found["adam"][-1], found["momentum"][-1]) < found["descent"][-1] / 5


def test_it_goes_through_every_topic_and_names_all_simulations(story):
    pages = story.evaluate("import('/js/core/pages.js').then(({ PAGES }) => PAGES)")
    seen = []
    for k, (topic, simulations) in enumerate(pages.items()):
        go(story, 8, (k + 0.5) / len(pages))
        expect(story.locator("#topic")).to_have_text(topic)
        expect(story.locator("#shelf img:visible")).to_have_count(len(simulations))
        seen += [link.get_attribute("href") for link in story.locator("#titles a").all()]
    assert seen == [href for simulations in pages.values() for href, *_ in simulations]
    assert story.evaluate("document.documentElement.scrollWidth <= innerWidth")
    go(story, 9)
    labs = sum(href.startswith("lab.html") for href in seen)
    expect(story.locator("#shelf .on")).to_have_count(labs)
    expect(story.locator("#shelf img:visible")).to_have_count(len(seen))
    # The words speak of what the pictures show, and name no number.
    words = [story.locator("section").nth(k).inner_text() for k in (8, 9)]
    assert words[0].startswith("The other simulations") and words[1].startswith("Labs")
    assert not any(str(count) in "".join(words) for count in (len(seen), labs, len(seen) - labs))


def test_the_bare_address_leads_there_once(browser, address):  # noqa: F811
    page = browser.new_context().new_page()
    page.goto(address)
    expect(page).to_have_url(re.compile("gradient-descent.html$"))
    expect(page.locator("body")).to_have_attribute("data-part", "1")
    page.goto(address)
    expect(page).to_have_url(re.compile(r"/playground\.html(#.*)?$"))
    page.wait_for_function("!document.body.hasAttribute('aria-busy')")
    page.context.close()
