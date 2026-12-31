"""The guide: one page to read, and each of its parts beside the simulation it speaks of."""

import pytest
from playwright.sync_api import expect
from test_page import SEEN, address, alone, browser, inside  # noqa: F401

PHONE = {"viewport": {"width": 390, "height": 844}, "is_mobile": True, "has_touch": True}
DESK = {"viewport": {"width": 1440, "height": 900}}
IDLE = "!document.body.hasAttribute('aria-busy')"


@pytest.fixture
def visit(browser, address):  # noqa: F811
    contexts, problems = [], []

    def go(place, **settings):
        context = browser.new_context(**(settings or DESK))
        contexts.append(context)
        page = context.new_page()
        page.add_init_script(SEEN)
        page.on("pageerror", lambda error: problems.append(str(error)))
        page.goto(alone(f"{address}{place}"))
        page.wait_for_load_state("networkidle")
        return page

    yield go
    for context in contexts:
        context.close()
    assert not problems


@pytest.mark.parametrize("settings", [DESK, PHONE], ids=["desk", "phone"])
def test_the_guide_has_contents_and_a_list_of_words_and_fits(visit, settings):
    page = visit("guide.html", **settings)
    chapters = page.locator("main > article")
    assert page.locator("#contents details > ol > li").count() == chapters.count()
    assert page.locator("#words li").count() == page.locator("main dfn").count()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def test_an_example_opens_with_its_part_beside_it(visit):
    page = visit("guide.html")
    page.locator("#holes .open a").nth(1).click()
    # The lab opens it, and the part stands beside it there as well.
    page = inside(page)
    page.wait_for_function(IDLE)
    beside = page.locator(".beside")
    expect(beside.locator("h2")).to_have_text("Matrix factorization")
    chosen = page.locator("#example option:checked")
    expect(chosen).to_have_text("Rank too high", timeout=30000)
    # The other example of the same page opens without leaving it.
    beside.get_by_role("link", name="A table of rank two").click()
    expect(chosen).to_have_text("A table of rank two")
    # The one that is open is marked, until a setting is changed.
    mark = beside.locator(".open [aria-current]")
    expect(mark).to_have_text("A table of rank two")
    page.wait_for_function(IDLE)
    page.locator("#data-controls input[type=range]").first.press("ArrowRight")
    expect(mark).to_have_count(0)
    assert "guide=holes" in page.url
    beside.get_by_role("link", name="Next").click()
    expect(page.locator(".beside h2")).to_have_text("Active learning")


def test_a_page_leads_to_its_part_and_the_guide_knows_where_one_was(visit):
    page = visit("lab.html?page=chaos&guide=chaos")
    page.goto(page.url.split("lab.html")[0] + "guide.html?for=lab.html%3Fpage%3Dforecast")
    expect(page.locator("#forecast h3")).to_be_in_viewport()
    expect(page.locator(".kept a")).to_have_text("Chaos and the limit of prediction")


def test_on_a_phone_the_words_stand_below_the_picture(visit):
    page = visit("lab.html?page=sampling&guide=chance&open=Only%20the%20slope", **PHONE)
    picture, words = (page.locator(one).bounding_box() for one in ("#stage", ".beside"))
    assert words["y"] >= picture["y"] + picture["height"]
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
