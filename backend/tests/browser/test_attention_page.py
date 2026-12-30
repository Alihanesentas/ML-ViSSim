"""The page on which a small transformer learns a task."""

import json
from urllib.parse import quote, unquote

import pytest
from playwright.sync_api import expect
from test_film import saved
from test_page import SEEN, address, browser  # noqa: F401

SMALL = {"task": "reverse", "length": 4, "symbols": 5, "steps": 60, "width": 16}


@pytest.fixture
def page(browser, address):  # noqa: F811
    page = browser.new_page(viewport={"width": 1440, "height": 900}, reduced_motion="reduce")
    page.add_init_script(SEEN)
    problems = []
    page.on("pageerror", lambda error: problems.append(str(error)))
    yield page
    page.close()
    assert not problems


def opened(page, address, **plan):  # noqa: F811
    page.goto(f"{address}attention.html#{quote(json.dumps(plan))}")
    ready(page)
    return page


def ready(page):
    """With little motion wanted, the page stops at the end of the training by itself."""
    page.wait_for_function(
        "!document.body.hasAttribute('aria-busy') && document.querySelector('#scores strong')",
        timeout=90_000,
    )


def plan_of(page):
    return json.loads(unquote(page.url.split("#")[1]))


def moved(page, slider, value):
    page.locator(slider).evaluate(
        "(e, v) => { e.value = v; e.dispatchEvent(new Event('input')); }", value
    )


def tiles(page, extra=""):
    return page.locator(f"#tiles button{extra}").all_inner_texts()


def percent(text):
    return float(text.split()[0])


def test_the_page_shows_the_numbers_of_the_backend(page, address):  # noqa: F811
    opened(page, address, **SMALL, sequence="abca")
    plan = plan_of(page)
    del plan["sequence"]
    job = page.request.post(f"{address}train_attention", data=plan).json()
    assert job["state"] == "done"
    last = job["moments"][-1]
    assert percent(page.locator("#scores strong").first.inner_text()) == pytest.approx(
        100 * last["answers"], abs=0.051
    )
    ask = {"id": job["id"], "sequence": "abca"}
    reading = page.request.post(f"{address}read_attention", data=ask).json()
    signs = [job["alphabet"][k] for k in reading["given"] + reading["frames"][-1]["written"]]
    assert tiles(page) == signs
    expect(page.locator("#now")).to_have_text("after 60 steps")
    moved(page, "#time", 0)
    expect(page.locator("#now")).to_have_text("after 0 steps")
    expect(page.locator("#say")).to_contain_text("learned nothing yet")


def test_writing_step_by_step(page, address):  # noqa: F811
    opened(page, address, **SMALL, sequence="abca")
    moved(page, "#place", 1)
    expect(page.locator("#all")).not_to_be_checked()
    expect(page.locator("#place-text")).to_have_text("symbol 2 of 4")
    expect(page.locator("#tiles .reading")).to_have_text(tiles(page)[5])
    chosen = page.locator("#next .chosen b").inner_text()
    assert chosen == tiles(page)[6]
    shares = [percent(t) for t in page.locator("#next span").all_inner_texts()]
    assert sum(shares) == pytest.approx(100, abs=0.5)
    assert max(shares) == percent(page.locator("#next .chosen span").inner_text())
    page.click("#tab-weights")
    rows = page.locator("#weights tr:has(td)")
    expect(rows).to_have_count(2)
    for row in rows.all():
        weights = [float(text) for text in row.locator("td").all_inner_texts()]
        assert len(weights) == 6 and sum(weights) == pytest.approx(100, abs=0.04)
    page.locator("h1").click()
    page.keyboard.press("ArrowRight")
    expect(page.locator("#place-text")).to_have_text("symbol 3 of 4")
    page.locator("#tiles button").first.click()
    expect(page.locator("#place-text")).to_have_text("reading")
    page.click("#write")
    expect(page.locator("#place-text")).to_have_text("symbol 4 of 4", timeout=30_000)


def test_the_picture_and_the_maps(page, address):  # noqa: F811
    opened(page, address, **SMALL)
    drawn = """() => { const c = document.getElementById('lines');
        const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
        let n = 0; for (let k = 3; k < d.length; k += 4) n += d[k] > 0; return n; }"""
    assert page.evaluate(drawn) > 2000
    page.locator("label", has_text="Heat maps").click()
    expect(page.locator("#tiles")).to_be_hidden()
    assert page.evaluate(drawn) > 20_000
    box = page.locator("#lines").bounding_box()
    page.mouse.move(box["x"] + box["width"] / 4, box["y"] + box["height"] * 0.45)
    expect(page.locator("#hover")).to_contain_text("looks at")
    page.click("#tab-space")
    expect(page.locator("#symbols circle")).to_have_count(6)
    expect(page.locator("#places-map circle")).to_have_count(8)
    expect(page.locator("#symbols-title")).to_contain_text("%")


def test_an_induction_head_can_be_turned_off(page, address):  # noqa: F811
    opened(page, address, **SMALL)
    page.get_by_label("Examples").select_option(label="An induction head")
    page.wait_for_function("document.querySelectorAll('.head').length === 4", timeout=60_000)
    ready(page)
    expect(page.locator("#say")).to_contain_text("It has found the rule")
    page.wait_for_function(
        "document.querySelector('#heads').dataset.frame === document.querySelector('#time').value"
    )
    left = [percent(t) for t in page.locator(".head strong").all_inner_texts()]
    worker = 2 if left[2] < left[3] else 3
    assert left[worker] < 10
    page.locator(".head .toggle").nth(worker).click()
    expect(page.locator("#say")).to_contain_text("With all heads")
    # Really calculated again: the same share that the backend found for this head before.
    assert percent(page.locator("#scores strong").first.inner_text()) == left[worker]
    expect(page.locator("#right-keys")).to_contain_text("with 1 head off")
    assert page.locator("#tiles .wrong").count() > 0
    page.locator(".head .toggle").nth(worker).click()
    expect(page.locator("#say")).to_contain_text("It has found the rule")


def test_late_numbers_of_the_heads_do_no_harm(page, address):  # noqa: F811
    # The answers wait until the test lets them go.
    page.add_init_script("""
        const ask = window.fetch;
        window.held = [];
        window.fetch = async (...what) => {
            const answer = await ask(...what);
            if (answer.url.endsWith("heads_attention") && window.held)
                await new Promise((done) => window.held.push(done));
            return answer;
        };
    """)
    opened(page, address)
    page.wait_for_function("window.held.length === 1")
    # The same training again, before that answer is there. The backend knows it by the same name.
    page.select_option("select[data-name=task]", "reverse")
    page.wait_for_function("window.held.length === 2")
    page.evaluate("window.held[0]()")
    page.wait_for_timeout(300)
    expect(page.locator("#heads small").first).to_have_text("")
    page.evaluate("window.held[1]()")
    expect(page.locator("#heads small").first).to_contain_text("Looks")


def test_an_own_sequence(page, address):  # noqa: F811
    opened(page, address, **SMALL)
    field = page.locator("#sequence")
    field.fill("dcba")
    field.press("Enter")
    expect(page.locator("#tiles button").first).to_have_text("d")
    ready(page)
    page.reload()
    ready(page)
    expect(field).to_have_value("dcba")
    field.fill("dcbz")
    field.press("Enter")
    expect(page.locator("#sequence-problem")).to_contain_text("is not one of the symbols")
    page.click("#another")
    expect(page.locator("#sequence-problem")).to_be_empty()
    # Longer sequences: the old one does not fit any more, so the page takes a new one.
    page.get_by_label("Symbols in a sequence", exact=True).fill("6")
    page.get_by_label("Symbols in a sequence", exact=True).press("Tab")
    expect(page.locator("#tiles button")).to_have_count(13, timeout=60_000)
    ready(page)
    assert len(field.input_value()) == 6 and plan_of(page)["length"] == 6


def test_a_text_of_your_own(page, address):  # noqa: F811
    text = "one two three four five six seven eight nine ten " * 6
    opened(page, address, task="text", length=12, steps=40, width=16, text=text, sequence="one t")
    assert "".join(tiles(page))[:5] == "one␣t"
    expect(page.locator("#scores")).to_contain_text("characters guessed right")
    page.locator("#text").fill("too short")
    page.locator("#text").blur()
    expect(page.locator("#text-problem")).to_contain_text("must have 200 to")


def test_a_long_training_can_be_stopped(page, address):  # noqa: F811
    plan = {**SMALL, "length": 12, "symbols": 12, "layers": 4, "heads": 4, "steps": 3000}
    page.goto(f"{address}attention.html#{quote(json.dumps(plan))}")
    expect(page.locator("#learning-text")).to_contain_text("of 3,000", timeout=60_000)
    page.locator("#cancel").click()
    ready(page)
    expect(page.locator("#learning")).to_be_hidden()
    expect(page.locator("#tiles button").first).to_be_visible()


@pytest.mark.parametrize("task", ["copy", "sort", "brackets"])
def test_every_task_can_be_chosen(page, address, task):  # noqa: F811
    opened(page, address, **SMALL | {"width": 32})
    page.get_by_label("Task", exact=True).select_option(task)
    page.wait_for_function("(t) => document.querySelector('#tiles').dataset.task === t", arg=task)
    ready(page)
    expect(page.locator("#say")).to_contain_text("It has found the rule")
    expect(page.locator("#message")).to_be_empty()


def test_the_training_can_be_saved_as_a_video(page, address):  # noqa: F811
    opened(page, address, **SMALL)
    button = page.locator("#film")
    _, video = saved(page, button.click)
    stage = page.locator("#lines").bounding_box()
    assert video["size"] == pytest.approx([stage["width"], stage["height"]], abs=2)
    first, last = video["pictures"]
    assert first["colors"] > 200
    different = first["image"] != last["image"]
    assert different
    expect(button).to_have_text("Save video")
    expect(page.locator("#place-text")).to_have_text("symbol 4 of 4")


def test_small_screens_do_not_scroll_sideways(browser, address):  # noqa: F811
    page = browser.new_page(viewport={"width": 390, "height": 800}, reduced_motion="reduce")
    page.add_init_script(SEEN)
    opened(page, address, **SMALL)
    assert page.evaluate("document.documentElement.scrollWidth") <= 390
    assert page.locator("#lines").bounding_box()["height"] > 400
    page.close()
