"""Time control: backwards, a part again and again, the moments of a run, and earlier runs."""

import json
from urllib.parse import unquote

import pytest
from playwright.sync_api import expect
from test_page import SEEN, address, alone, browser  # noqa: F401

QUIET = """!document.body.hasAttribute('aria-busy') && document.querySelector('#marks')
  && Number(document.querySelector('#time').max) > 1"""
AT = "Math.floor(document.querySelector('#time').valueAsNumber)"
PAGES = [
    "lab.html?page=curves",
    "index.html",
    "network.html",
    "clusters.html",
    "borders.html",
    "race.html",
    "compare-surfaces.html",
    "physics.html",
    "diffusion.html",
]


@pytest.fixture
def page(browser):  # noqa: F811
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    page.add_init_script(SEEN)
    problems = []
    page.on("pageerror", lambda error: problems.append(str(error)))
    yield page
    page.close()
    assert not problems


def opened(page, address, name):  # noqa: F811
    page.goto(alone(address + name))
    quiet(page)


def quiet(page):
    page.wait_for_timeout(120)
    page.wait_for_function(QUIET, timeout=60_000)


def plan(page):
    return json.loads(unquote(page.url.split("#")[1]))


def moments(page, rows, **how):
    """What `moments.js` finds in made values: [[place, kinds]], and the words of each."""
    return page.evaluate(
        """async ([rows, how]) => {
          const { momentsOf } = await import('/js/core/moments.js');
          if (how.log) how.scale = (v) => Math.log(v);
          return momentsOf(rows, how).map(({ at, kind, words }) => [at, kind, words]);
        }""",
        [rows, how],
    )


def test_the_moments_are_those_of_the_values(page, address):  # noqa: F811
    opened(page, address, "lab.html?page=curves")
    kinds = lambda found: [(at, kind) for at, kind, _ in found]  # noqa: E731
    # It falls to its lowest value and rises again, without a jump.
    bowl = [(k - 6) ** 2 / 10 + 1 for k in range(11)]
    assert kinds(moments(page, [bowl], names=["cost"])) == [(6, "lowest")]
    assert moments(page, [bowl], names=["cost"])[0][2] == "Lowest cost, 1"
    # It falls until the end: there is no place to go to.
    assert moments(page, [[10 - k for k in range(11)]]) == []
    # A constant has no moments, and neither have two values.
    assert moments(page, [[3] * 20]) == [] and moments(page, [[3, 1]]) == []
    # From place 5 on it is within a hundredth of the range from 0 to 10.
    calm = [10, 7, 4, 2, 1, 0.09, 0.08, 0.06, 0.04, 0.02, 0]
    assert kinds(moments(page, [calm])) == [(5, "settles")]
    # One step up by 6 of 10. Less than a quarter of the range is no jump.
    assert (4, "jumps") in kinds(moments(page, [[10, 6, 3, 1, 7, 5, 3, 1, 0]], names=["cost"]))
    assert all(kind != "jumps" for _, kind in kinds(moments(page, [[10, 6, 3, 1, 3, 2, 0]])))
    # Ten times the first value, and never again below it.
    wild = [1, 2, 4, 8, 16, 32, 64, 128]
    assert (4, "diverges") in kinds(moments(page, [wild], log=True))
    assert all(kind != "diverges" for _, kind in kinds(moments(page, [wild], either=True)))
    # The validation loss rises by more than a tenth while the training loss goes on falling.
    training = [1 / (k + 1) for k in range(12)]
    rising = [1, 0.8, 0.6, 0.5, 0.45, 0.46, 0.48, 0.5, 0.53, 0.56, 0.6, 0.65]
    found = moments(page, [training, rising], names=["training loss", "validation loss"], held=1)
    assert [4, "overfits"] == found[0][:2] and "overfitting" in found[0][2]
    # Without a training that falls it is only the lowest value.
    flat = moments(page, [[1] * 12, rising], held=1)
    assert kinds(flat) == [(4, "lowest")]
    # Places without a value are left out, and nothing is said of them.
    assert kinds(moments(page, [[5, None, 3, 1, 1.5, None]])) == [(3, "lowest")]


def test_the_mark_of_overfitting_stands_at_the_lowest_validation_loss(page, address):  # noqa: F811
    opened(page, address, "network.html")
    marks = page.locator("#marks .moment")
    expect(marks).not_to_have_count(0)
    best = page.evaluate(
        "Number(document.querySelector('#about').innerText.match(/epoch (\\d+)/)[1])"
    )
    page.keyboard.press("Home")
    assert page.evaluate(AT) == 0
    page.keyboard.press(".")
    assert page.locator("#now").inner_text().startswith(f"Epoch {best} ")
    page.keyboard.press("End")
    page.keyboard.press(",")
    assert page.locator("#now").inner_text().startswith(f"Epoch {best} ")


@pytest.mark.parametrize("name", PAGES)
def test_steps_strides_and_ends(page, address, name):  # noqa: F811
    opened(page, address, name)
    last = page.evaluate("Number(document.querySelector('#time').max)")
    page.keyboard.press("Home")
    assert page.evaluate(AT) == 0
    page.keyboard.press("ArrowRight")
    assert page.evaluate(AT) == 1
    page.keyboard.press("Shift+ArrowRight")
    assert page.evaluate(AT) == min(11, last)
    page.keyboard.press("Shift+ArrowLeft")
    assert page.evaluate(AT) == max(min(11, last) - 10, 0)
    page.keyboard.press("End")
    assert page.evaluate(AT) == last


@pytest.mark.parametrize("name", PAGES)
def test_backwards(page, address, name):  # noqa: F811
    opened(page, address, name)
    page.keyboard.press("End")
    last = page.evaluate(AT)
    page.keyboard.press("b")
    expect(page.locator("#play")).to_have_attribute("aria-label", "Pause")
    page.wait_for_function(f"{AT} < {last}", timeout=20_000)
    page.keyboard.press(" ")
    expect(page.locator("#play")).to_have_attribute("aria-label", "Play")
    there = page.evaluate(AT)
    page.wait_for_timeout(300)
    assert page.evaluate(AT) == there < last
    # It ends at the start by itself.
    page.evaluate("import('/js/core/page.js').then(({ goTo }) => goTo(2))")
    page.keyboard.press("b")
    page.wait_for_function(f"{AT} === 0", timeout=20_000)
    expect(page.locator("#play")).to_have_attribute("aria-label", "Play")


@pytest.mark.parametrize("name", ["clusters.html", "physics.html"])
def test_a_part_again_and_again(page, address, name):  # noqa: F811
    opened(page, address, name)
    go = "(place) => import('/js/core/page.js').then(({ goTo }) => goTo(place))"
    page.evaluate(go, 2)
    page.keyboard.press("[")
    page.evaluate(go, 5)
    page.keyboard.press("]")
    expect(page.locator("#part-said")).to_have_text("2 to 5")
    page.evaluate(
        f"""() => {{ window.seen = [];
        const look = () => {{ seen.push({AT}); requestAnimationFrame(look); }}; look(); }}"""
    )
    page.locator("#play").click()
    page.wait_for_function(
        "seen.filter((place, k) => k && place === 2 && seen[k - 1] === 5).length >= 2",
        timeout=20_000,
    )
    assert page.evaluate("Math.min(...seen) >= 2 && Math.max(...seen) <= 5")
    page.keyboard.press(" ")
    page.keyboard.press("l")
    expect(page.locator("#part-said")).to_have_text("")


def test_shift_and_the_pointer_choose_a_part(page, address):  # noqa: F811
    opened(page, address, "index.html")
    box = page.locator("#time").bounding_box()
    last, y = page.evaluate("Number(document.querySelector('#time').max)"), box["y"] + 20
    page.keyboard.down("Shift")
    page.mouse.move(box["x"] + box["width"] * 0.25, y)
    page.mouse.down()
    page.mouse.move(box["x"] + box["width"] * 0.5, y, steps=4)
    page.mouse.up()
    page.keyboard.up("Shift")
    from_, to = (int(one) for one in page.locator("#part-said").inner_text().split(" to "))
    assert abs(from_ - last / 4) <= 1 and abs(to - last / 2) <= 1


CHANGES = {
    "lab.html?page=curves": ("#data-controls", None),
    "index.html": ("#walkers", "0.02"),
    "network.html": ("#data-controls", None),
    "clusters.html": ("#search-controls", None),
    "borders.html": ("#data-controls", None),
    "race.html": ("#race-controls", None),
    "compare-surfaces.html": ("#data-controls", None),
    "physics.html": ("#network-controls", None),
    "maze.html": ("#reward-controls", None),
}


@pytest.mark.parametrize("name", CHANGES)
def test_undo_redo_and_the_list(page, address, name):  # noqa: F811
    opened(page, address, name)
    where, wanted = CHANGES[name]
    entries, depth = page.locator("#earlier button"), page.evaluate("history.length")
    first = page.url
    field = page.locator(f"{where} input[type=number]").first
    low, high, old = (
        float(field.evaluate(f"(one) => one.{key}")) for key in ("min", "max", "value")
    )
    field.fill(wanted or str(round(min(old + 3, high) if old < high else low)))
    field.press("Enter")
    page.wait_for_function(
        "document.querySelectorAll('#earlier button').length === 2", timeout=60_000
    )
    quiet(page)
    second = page.url
    assert second != first
    assert "→" in entries.first.inner_text()
    page.keyboard.press("ControlOrMeta+z")
    page.wait_for_function("(url) => location.href === url", arg=first, timeout=60_000)
    quiet(page)
    page.keyboard.press("ControlOrMeta+Shift+z")
    page.wait_for_function("(url) => location.href === url", arg=second, timeout=60_000)
    quiet(page)
    # The list leads to the same place, and a click in it is a change that can be undone.
    page.locator("#more-time").click()
    expect(entries).to_have_count(2)
    expect(entries.first).to_have_attribute("aria-current", "true")
    entries.last.click()
    page.wait_for_function("(url) => location.href === url", arg=first, timeout=60_000)
    quiet(page)
    page.locator("#undo-change").click()
    page.wait_for_function("(url) => location.href === url", arg=second, timeout=60_000)
    # The Back button of the browser still leads to the page before.
    assert page.evaluate("history.length") == depth


def test_an_added_point_and_an_example_are_changes(page, address):  # noqa: F811
    opened(page, address, "lab.html?page=curves")
    plane = page.locator("#plane").bounding_box()
    page.mouse.click(plane["x"] + plane["width"] * 0.4, plane["y"] + plane["height"] * 0.4)
    newest = page.locator("#earlier b").first
    expect(newest).to_have_text("1 point added", timeout=30_000)
    quiet(page)
    page.select_option("#example", "1")
    expect(newest).to_contain_text("Example: ", timeout=30_000)
    quiet(page)
    page.keyboard.press("ControlOrMeta+z")
    page.wait_for_function("location.hash.includes('added')", timeout=30_000)
    quiet(page)
    assert len(plan(page)["added"]) == 1


def test_the_run_before_is_pale_in_the_chart(page, address):  # noqa: F811
    opened(page, address, "network.html")
    # A line is drawn twice: all of it, and once more the part up to the present step.
    dashed = """new Set([...document.querySelectorAll('#loss path[style*=dasharray]')]
      .map((line) => line.getAttribute('d'))).size"""
    now = "[...document.querySelectorAll('#loss path')].at(-1).getAttribute('d')"
    assert page.evaluate(dashed) == 0
    before = page.evaluate(now)
    page.locator("#data-controls [data-name=noise] input[type=number]").fill("0.3")
    page.keyboard.press("Enter")
    page.wait_for_function(f"{dashed} === 2", timeout=60_000)
    assert page.evaluate(now) != before


@pytest.mark.parametrize("name", [*PAGES, "maze.html", "gan.html", "attention.html"])
def test_nothing_is_wider_than_a_phone(browser, address, name):  # noqa: F811
    phone = browser.new_page(viewport={"width": 412, "height": 915}, has_touch=True)
    phone.add_init_script(SEEN)
    phone.goto(alone(address + name))
    phone.wait_for_function("document.querySelector('#marks')", timeout=60_000)
    phone.locator("#more-time").click()
    box = phone.locator("#time-panel").bounding_box()
    assert box["x"] >= 0 and box["x"] + box["width"] <= 412.5 and box["y"] >= 0
    assert phone.evaluate("document.documentElement.scrollWidth") <= 412
    phone.close()
