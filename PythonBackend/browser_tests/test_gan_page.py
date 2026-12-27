"""The page on which two networks play against each other."""

import json
import re
from base64 import b64decode
from urllib.parse import quote

import numpy as np
import pytest
from playwright.sync_api import expect
from test_diffusion_page import fact, go_to, plan_of
from test_film import saved
from test_page import address, browser  # noqa: F401

QUICK = {"steps": 60, "g_neurons": 16, "d_neurons": 16, "g_layers": 2, "d_layers": 2, "batch": 32}


def place(address, **plan):  # noqa: F811
    return f"{address}gan.html#{quote(json.dumps(QUICK | plan))}"


def shown(page):
    """Waits until the game is over, and stops the playback."""
    page.wait_for_function(
        "!document.body.hasAttribute('aria-busy') && document.querySelector('#scores strong')",
        timeout=120_000,
    )
    if page.get_by_role("button", name="Pause").count():
        page.get_by_role("button", name="Pause").click()


def game(page, address):  # noqa: F811
    """The game of the page, as the backend tells it."""
    job = page.request.post(f"{address}begin_gan", data=plan_of(page)).json()
    parts, frames, losses = job["parts"], job["frames"], job["losses"]
    while job["state"] == "learning" or job["more"]:
        asked = {"id": job["id"], "since": len(losses), "frames": len(frames)}
        job = page.request.post(f"{address}train_gan", data=asked).json()
        frames, losses = frames + job["frames"], losses + job["losses"]
    return parts, frames, losses


def pairs(text):
    return np.frombuffer(b64decode(text), "<f4").reshape(-1, 2)


@pytest.fixture
def page(browser, address):  # noqa: F811
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    problems = []
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.goto(place(address))
    shown(page)
    yield page
    page.close()
    assert not problems


def test_the_page_shows_the_numbers_of_the_game(page, address):  # noqa: F811
    parts, frames, losses = game(page, address)
    assert (len(frames), len(losses)) == (61, 60)
    for k in (60, 0, 25):
        go_to(page, k)
        frame = frames[k]
        expect(page.locator("#now")).to_have_text(f"Step {k} of 60")
        numbers = page.locator("#scores strong")
        expect(numbers.nth(0)).to_have_text(f"{frame['distance']:.3f}")
        expect(numbers.nth(2)).to_have_text(f"{frame['covered']} of {parts}")
        if k:
            shown_loss = float(fact(page, "Loss of the discriminator"))
            assert shown_loss == pytest.approx(losses[k - 1][0], rel=6e-3)
    page.get_by_role("tab", name="Parts of the shape").click()
    expect(page.locator("#shares .bar")).to_have_count(parts)
    assert page.locator("#covered path").count()


def test_points_only_ever_stand_at_calculated_places(page, address):  # noqa: F811
    _parts, frames, _losses = game(page, address)
    made = [pairs(frame["made"]) for frame in frames]
    # Everything the page draws goes through setFrame, which gets hold of the places here.
    page.evaluate(
        """async () => { const { RivalScene } = await import('./rivalscene.js');
        window.drawn = []; const before = RivalScene.prototype.setFrame;
        RivalScene.prototype.setFrame = function (k) { before.call(this, k);
          const at = this.made.geometry.attributes.position.array;
          drawn.push([this.frame, at[0], at[2], at[at.length - 3], at[at.length - 1]]); }; }"""
    )
    page.get_by_role("button", name="Play", exact=True).click()
    expect(page.get_by_role("button", name="Play", exact=True)).to_be_visible(timeout=30_000)
    for moment in (0, 13, 39):
        go_to(page, moment)
    drawn = page.evaluate("drawn")
    assert [k for k, *_ in drawn[-4:]] == [60, 0, 13, 39]
    for k, *places in drawn:
        first, last = made[k][0], made[k][-1]
        right = [first[0] / 2.2, -first[1] / 2.2, last[0] / 2.2, -last[1] / 2.2]
        assert places == pytest.approx(right, rel=1e-6)


def test_hills_pushes_bent_noise_and_the_trail(page):
    page.evaluate(
        """async () => { const { RivalScene } = await import('./rivalscene.js');
        const before = RivalScene.prototype.setFrame;
        RivalScene.prototype.setFrame = function (k) { before.call(this, k); window.game = this; };
        }"""
    )
    lines = "(name) => [game[name].visible, game[name].geometry.attributes.position.count]"
    page.get_by_label("Pushes").check(force=True)
    # An arrow is three lines for each of 300 points.
    assert page.evaluate(lines, "arrows") == [True, 300 * 6]
    page.get_by_label("Bent noise").check(force=True)
    assert page.evaluate(lines, "sheet") == [True, 2 * 17 * 32 * 2]
    expect(page.locator("#sheet-hint")).to_be_visible()
    page.get_by_label("Trail").check(force=True)
    assert page.evaluate(lines, "trail")[0]
    page.get_by_role("checkbox", name="Real points").uncheck(force=True)
    assert not page.evaluate(lines, "real")[0]
    page.locator("label", has_text="Hills").click()
    expect(page.locator("#labels")).to_contain_text("taken for real")
    expect(page.locator("#opinion")).to_be_hidden()
    page.locator("label", has_text="Flat").click()
    expect(page.locator("#labels")).to_be_empty()


def test_a_shape_of_ones_own(page):
    box = page.locator("#pad").bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    page.mouse.move(x - 60, y)
    page.mouse.down()
    page.mouse.move(x + 60, y, steps=12)
    page.mouse.up()
    page.wait_for_function("location.hash.includes('drawing')")
    shown(page)
    drawing = plan_of(page)["drawing"]
    page.reload()
    shown(page)
    assert plan_of(page)["drawing"] == drawing
    expect(page.get_by_label("Shape", exact=True)).to_have_value("drawing")
    page.get_by_role("button", name="Clear").click()
    page.get_by_label("Shape", exact=True).select_option("ring")
    page.wait_for_function("location.hash.includes('ring')")
    shown(page)
    expect(page.locator("#scores strong").nth(2)).to_contain_text("of 8")


def test_the_penalty_belongs_to_one_loss(page):
    penalty = page.get_by_role("slider", name="Penalty")
    expect(penalty).to_have_count(0)
    page.get_by_label("Loss", exact=True).select_option("wgan")
    page.wait_for_function("location.hash.includes('wgan')")
    shown(page)
    expect(penalty).to_have_count(1)
    expect(page.locator("#about")).to_contain_text("Mean score of real points")


def test_a_game_can_be_stopped(browser, address):  # noqa: F811
    page = browser.new_page()
    # The page waits for every part, so the game stands still while this one is held back.
    held = []
    page.route("**/train_gan", lambda route: held.append(route))
    page.goto(place(address, steps=10_000, g_neurons=100))
    page.get_by_role("button", name="Stop learning").click()
    for route in held:
        route.continue_()
    page.unroute("**/train_gan")
    shown(page)
    expect(page.locator("#cancel")).to_be_hidden()
    step = page.evaluate("document.querySelector('#time').max")
    assert int(step) < 120
    page.close()


def test_the_game_can_be_saved_as_a_video(page):
    button = page.locator("#film")
    _, video = saved(page, button.click)
    stage = page.locator("#surface").bounding_box()
    assert video["size"] == pytest.approx([stage["width"], stage["height"]], abs=2)
    first, end = video["pictures"]
    assert first["colors"] > 200 and end["colors"] > 200
    assert first["image"] != end["image"]
    expect(button).to_have_text("Save video")


def test_keys_step_through_the_game(page):
    go_to(page, 10)
    page.locator("#facts").click()
    page.keyboard.press("ArrowRight")
    expect(page.locator("#now")).to_have_text("Step 11 of 60")
    page.keyboard.press("r")
    expect(page.locator("#now")).to_have_text("Step 0 of 60")


def middle_turns(frames):
    """How often the middle of the made points goes round the origin."""
    x, y = np.array([frame["middle"] for frame in frames]).T
    angle = np.unwrap(np.arctan2(y, x))
    return np.ptp(angle) / (2 * np.pi)


def last(frames, key):
    """The mean of the last quarter of the game, because a game never quite rests."""
    return np.mean([frame[key] for frame in frames[-len(frames) // 4 :]])


# A game like this is chaotic, so other processors end elsewhere. The limits leave room for that:
# they hold for other seeds as well.
SHOWN = {
    "A good game": lambda frames, _losses: (
        last(frames, "covered") > 16
        and last(frames, "distance") < 0.15
        and 0.4 < last(frames, "answer_made") < 0.6
    ),
    "Mode collapse": lambda frames, _losses: last(frames, "covered") < 4.5,
    "The same dots with WGAN": lambda frames, _losses: (
        last(frames, "covered") > 6.5 and frames[-1]["covered"] >= 7
    ),
    "Too strong a discriminator": lambda frames, losses: (
        losses[-1][0] < 1e-3 and last(frames, "pushed") < 1e-3 and last(frames, "covered") < 1
    ),
    "Round in circles": lambda frames, _losses: middle_turns(frames) > 3,
}


@pytest.mark.parametrize("example", SHOWN)
def test_the_examples_show_what_they_say(page, address, example):  # noqa: F811
    before = page.url
    page.get_by_label("Examples").select_option(label=example)
    page.wait_for_function("(old) => location.href !== old", arg=before)
    shown(page)
    _parts, frames, losses = game(page, address)
    assert SHOWN[example](frames, losses)
    expect(page.locator("#message")).to_be_empty()
    if example == "Round in circles":
        go_to(page, len(frames) - 1)
        assert float(fact(page, "Times round the middle")) == pytest.approx(
            middle_turns(frames), abs=0.06
        )
    if example == "Too strong a discriminator":
        go_to(page, len(frames) - 1)
        expect(page.locator("#say")).to_contain_text("pushes them nowhere")


def test_every_other_example_opens(page):
    names = page.locator("#example option:not([disabled])").all_inner_texts()
    assert set(SHOWN) < set(names)
    # Held back, a game stands at its first moment. That is enough to see that it begins.
    page.route("**/train_gan", lambda route: None)
    for name in names:
        if name in SHOWN:
            continue
        before = page.url
        page.get_by_label("Examples").select_option(label=name)
        page.wait_for_function("(old) => location.href !== old", arg=before)
        expect(page.locator("#now")).to_have_text(re.compile("^Step 0 of"))
        expect(page.locator("#message")).to_be_empty()


def test_a_phone_shows_everything_without_scrolling_sideways(browser, address):  # noqa: F811
    context = browser.new_context(
        viewport={"width": 390, "height": 844}, has_touch=True, is_mobile=True
    )
    page = context.new_page()
    page.goto(place(address))
    shown(page)
    assert page.evaluate("document.documentElement.scrollWidth") <= 390
    small = page.evaluate(
        "[...document.querySelectorAll('button, select')]"
        ".filter((e) => e.offsetHeight && e.offsetHeight < 40).map((e) => e.id || e.textContent)"
    )
    assert small == []
    context.close()
