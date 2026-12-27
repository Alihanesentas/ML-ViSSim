"""256 walks at once, in place of the few chosen ones."""

import pytest
from playwright.sync_api import expect
from test_page import SEEN, address, browser, page, ready  # noqa: F401


def counts(page):  # noqa: F811
    """How many balls the picture counts for every valley, and the words next to them."""
    lines = page.locator("#crowd span").all_inner_texts()
    return [(int(number), words) for number, words in (line.split(" ", 1) for line in lines)]


def to_the_end(page):  # noqa: F811
    if page.get_by_role("button", name="Pause").count():
        page.get_by_role("button", name="Pause").click()
    page.evaluate(
        "() => { const t = document.querySelector('#time');"
        "t.value = t.max; t.dispatchEvent(new Event('input')); }"
    )


def swarmed(page):  # noqa: F811
    ready(page)
    expect(page.locator("#swarm")).to_have_attribute("aria-pressed", "true")


def test_the_example_shows_which_valley_catches_which_start(page, address):  # noqa: F811
    page.select_option("#example", label="256 balls, four valleys")
    swarmed(page)
    expect(page.locator("#crowd strong")).to_have_text("256 × Gradient descent")
    page.locator("#reset").click()
    *valleys, others = counts(page)
    assert len(valleys) == 4 and all(number == 0 for number, _ in valleys)
    assert others == (256, "on their way")
    to_the_end(page)
    # Every ball has come to rest, and the numbers are those of the walks themselves.
    walks = {
        "model": "himmelblau",
        "data_id": "default_data",
        "algorithm": "GradientDescent",
        "hyperparameters": {"learning_rate": 0.005},
        "side": 16,
    }
    place = page.request.post(f"{address}try_starts", data=walks).json()["place"]
    assert [number for number, _ in counts(page)] == [place.count(k) for k in range(4)]
    assert sum(number for number, _ in counts(page)) == 256


def test_a_swarm_can_be_called_and_sent_away(page):  # noqa: F811
    before = page.locator("#now").inner_text()
    page.locator("#swarm").click()
    swarmed(page)
    page.locator("#swarm").click()
    expect(page.locator("#swarm")).to_have_attribute("aria-pressed", "false")
    expect(page.locator("#crowd")).to_be_hidden()
    expect(page.locator("#now")).to_have_text(before)
    # New settings need a new swarm.
    page.locator("#swarm").click()
    swarmed(page)
    page.fill("#max-steps", "50")
    page.press("#max-steps", "Tab")
    expect(page.locator("#swarm")).to_have_attribute("aria-pressed", "false")


def test_another_algorithm_can_lead_the_swarm(page):  # noqa: F811
    page.select_option("#example", label="Stuck in the wrong valley")
    ready(page)
    page.locator("#swarm").click()
    swarmed(page)
    expect(page.locator("#crowd strong")).to_have_text("256 × Gradient descent")
    steps = page.locator("#time").get_attribute("max")
    page.locator("#swarm-for label", has_text="Momentum").click()
    expect(page.locator("#crowd strong")).to_have_text("256 × Momentum")
    swarmed(page)
    # Momentum rolls up and down for a long time before it comes to rest.
    assert int(page.locator("#time").get_attribute("max")) > 3 * int(steps)
    to_the_end(page)
    assert sum(number for number, _ in counts(page)) == 256


@pytest.mark.parametrize("view", ["2D map", "Solid", "True height", "Compressed"])
def test_the_swarm_is_drawn_in_every_view(page, view):  # noqa: F811
    page.emulate_media(reduced_motion="reduce")
    page.select_option("#example", label="256 balls, four valleys")
    swarmed(page)
    page.locator("#reset").click()
    page.locator("#view label", has_text=view).click()
    page.wait_for_timeout(600)
    first = page.locator("#surface").screenshot()
    to_the_end(page)
    page.wait_for_timeout(300)
    assert page.locator("#surface").screenshot() != first


def test_on_a_phone_the_numbers_leave_the_picture_free(browser, address):  # noqa: F811
    context = browser.new_context(viewport={"width": 360, "height": 640}, has_touch=True)
    page = context.new_page()  # noqa: F811
    page.add_init_script(SEEN)
    page.goto(address)
    page.select_option("#example", label="256 balls, four valleys")
    expect(page.locator("#crowd span")).to_have_count(5, timeout=30000)
    crowd, places = (page.locator(part).bounding_box() for part in ("#crowd", "#places"))
    assert crowd["height"] < 70 and crowd["y"] + crowd["height"] < places["y"]
    # The numbers are written anew at every step, so they are read all at once.
    lines = page.evaluate("""() =>
        [...document.querySelectorAll("#crowd span")].map((line) => line.innerText)""")
    assert len(lines) == 5 and all(line.strip().isdigit() for line in lines)
    context.close()
