"""The page on which a diffusion model turns noise into a shape."""

import json
from base64 import b64decode
from urllib.parse import quote, unquote

import numpy as np
import pytest
from playwright.sync_api import Error, expect
from test_film import saved
from test_page import address, alone, browser, stop  # noqa: F401

from services.diffusion.diffusion_service import Plan
from services.diffusion.diffusion_trainings import Training

QUICK = {"steps": 400, "neurons": 32, "noise_steps": 40, "walk_steps": 40, "points": 300}


def place(address, **plan):  # noqa: F811
    return f"{address}diffusion.html#{quote(json.dumps(QUICK | plan))}"


def shown(page):
    """Waits until the training is over and every small picture is drawn."""
    page.wait_for_function(
        "!document.body.hasAttribute('aria-busy') && document.querySelector('#scores strong')"
        " && !document.querySelector('#strip').hasAttribute('aria-busy')",
        timeout=90_000,
    )
    stop(page)


def go_to(page, step):
    page.evaluate(
        "(k) => { const t = document.querySelector('#time'); t.value = k;"
        "t.dispatchEvent(new Event('input')); }",
        step,
    )


def fact(page, name):
    return page.locator(f"#about dt:text-is('{name}') + dd").inner_text()


def plan_of(page):
    return json.loads(unquote(page.url.split("#")[1]))


@pytest.fixture
def page(browser, address):  # noqa: F811
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    problems = []
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.goto(alone(place(address)))
    shown(page)
    yield page
    page.close()
    assert not problems


def test_the_page_shows_the_numbers_of_the_walk(page, address):  # noqa: F811
    plan = plan_of(page)
    job = page.request.post(f"{address}begin_diffusion", data=plan).json()
    assert job["state"] == "done" and len(job["moments"]) == page.locator("#strip button").count()
    walk = page.request.post(
        f"{address}walk_diffusion", data=plan | {"id": job["id"], "moment": 7}
    ).json()
    expect(page.locator("#scores strong").first).to_have_text(f"{walk['distance'][-1]:.3f}")
    expect(page.locator("#scores strong").last).to_have_text(f"{walk['floor']['mean']:.3f}")
    go_to(page, 20)
    expect(page.locator("#now")).to_have_text(
        f"t = 20 · {100 * (1 - walk['kept'][20]):.0f} % noise"
    )
    assert float(fact(page, "Distance moved in this step")) == pytest.approx(
        walk["distance"][20], rel=6e-3
    )
    # An earlier moment of the training shows the walk of that network.
    page.locator("#strip button").nth(2).click()
    expect(page.locator("#moment-text")).to_have_text(f"{job['moments'][2]['step']} steps")
    assert float(fact(page, "Training loss")) == pytest.approx(
        job["moments"][2]["loss_own"], rel=1e-3
    )


def test_points_only_ever_stand_at_calculated_places(page, address):  # noqa: F811
    plan = plan_of(page)
    job = page.request.post(f"{address}begin_diffusion", data=plan).json()
    asked = plan | {"id": job["id"], "moment": 7}
    walk = page.request.post(f"{address}walk_diffusion", data=asked).json()
    path = np.frombuffer(b64decode(walk["path"]), "<f4").reshape(41, 300, 2)
    # Everything the page draws goes through setFrame, which gets hold of the places here.
    page.evaluate(
        """async () => { const { Cloud } = await import('./js/diffusion/cloud.js');
        window.drawn = []; const before = Cloud.prototype.setFrame;
        Cloud.prototype.setFrame = function (k) { before.call(this, k);
          const at = this.points.geometry.attributes.position.array;
          drawn.push([this.frame, at[1], at[2], at[at.length - 2], at[at.length - 1]]); }; }"""
    )
    page.get_by_role("button", name="Play").click()
    expect(page.get_by_role("button", name="Play")).to_be_visible(timeout=20_000)
    for step in (0, 13, 39):
        go_to(page, step)
    drawn = page.evaluate("drawn")
    assert [k for k, *_ in drawn[-4:]] == [40, 0, 13, 39]
    for k, *places in drawn:
        first, last = path[k, 0], path[k, -1]
        assert places == [first[1], -first[0], last[1], -last[0]]


def test_the_way_into_the_noise_and_the_view_through_time(page):
    page.locator("label", has_text="Shape → noise").click()
    expect(page.locator("#now")).to_have_text("t = 40 · 100 % noise", timeout=20_000)
    assert fact(page, "Noise added") == "40 of 40 times"
    page.locator("label", has_text="Through time").click()
    expect(page.locator("#labels")).to_contain_text("noise")
    expect(page.locator("#labels span").first).to_be_visible(timeout=20_000)
    page.locator("label", has_text="Noise → shape").click()
    expect(page.locator("#now")).to_have_text("t = 0 · 0 % noise", timeout=20_000)
    page.locator("label", has_text="Arrows").click()
    expect(page.locator("#arrow-hint")).to_be_visible()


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
    assert plan_of(page)["shape"] == "drawing" and len(drawing) > 60
    page.reload()
    shown(page)
    assert plan_of(page)["drawing"] == drawing
    expect(page.get_by_label("Shape", exact=True)).to_have_value("drawing")
    page.get_by_role("button", name="Clear").click()
    page.get_by_label("Shape", exact=True).select_option("heart")
    page.wait_for_function("location.hash.includes('heart')")
    shown(page)


def test_a_word_and_a_walk_without_new_training(page):
    page.get_by_label("Shape", exact=True).select_option("text")
    page.get_by_label("Text", exact=True).fill("HI")
    page.wait_for_function("location.hash.includes('%22HI%22')")
    shown(page)
    asked = []
    page.on("request", lambda request: asked.append(request.url.split("/")[-1]))
    page.get_by_label("Sampler").select_option("ddpm")
    page.wait_for_function("location.hash.includes('ddpm')")
    shown(page)
    assert "walk_diffusion" in asked and "train_diffusion" not in asked
    # The way back needs none either: the page finds the network it has trained.
    page.reload()
    shown(page)
    assert "train_diffusion" not in asked


def test_a_training_can_be_stopped(browser, address):  # noqa: F811
    page = browser.new_page()
    # The page waits for every part, so the training stands still while this one is held back.
    held = []
    page.route("**/train_diffusion", lambda route: held.append(route))
    page.goto(alone(place(address, steps=10_000, neurons=100)))
    page.get_by_role("button", name="Stop").click()
    page.wait_for_function("document.querySelector('#scores strong')")
    for route in held:
        route.continue_()
    page.unroute("**/train_diffusion")
    shown(page)
    expect(page.locator("#learning")).to_be_hidden()
    assert page.locator("#strip button").count() < 8
    # Another walk needs no training, so it does not go on with it.
    asked = []
    page.on("request", lambda request: asked.append(request.url.split("/")[-1]))
    page.get_by_label("Sampler").select_option("ddpm")
    page.wait_for_function("location.hash.includes('ddpm')")
    shown(page)
    assert "walk_diffusion" in asked and "train_diffusion" not in asked
    page.close()


@pytest.mark.parametrize(
    ("example", "says"),
    [
        ("Generating a heart", "As close to the real points"),
        ("Memorization", "Overfitting"),
    ],
)
def test_the_examples_show_what_they_say(page, example, says):
    before = page.url
    page.get_by_label("Examples").select_option(label=example)
    page.wait_for_function("(old) => location.href !== old", arg=before)
    shown(page)
    expect(page.locator("#say")).to_contain_text(says)
    page.get_by_role("tab", name="Loss").click()
    assert page.locator("#loss path").count() >= 3
    page.get_by_role("tab", name="During sampling").click()
    assert page.locator("#distance path").count() >= 1
    expect(page.locator("#message")).to_be_empty()


def test_keys_step_through_the_walk(page):
    go_to(page, 10)
    # A click beside the charts. In a chart the arrow keys follow its own axis, here t.
    page.locator("#facts").click(position={"x": 4, "y": 4})
    expect(page.locator("#now")).to_contain_text("t = 30 ")
    page.keyboard.press("ArrowRight")
    expect(page.locator("#now")).to_contain_text("t = 29 ")
    page.keyboard.press("r")
    expect(page.locator("#now")).to_contain_text("t = 40 ")


def test_the_walk_can_be_saved_as_a_video(page):
    button = page.locator("#film")
    _, video = saved(page, button.click)
    stage = page.locator("#surface").bounding_box()
    assert video["size"] == pytest.approx([stage["width"], stage["height"]], abs=2)
    first, last = video["pictures"]
    assert first["colors"] > 200 and last["colors"] > 200
    changed = first["image"] != last["image"]
    assert changed
    expect(button).to_have_text("Save video")


def test_small_screens_do_not_scroll_sideways(browser, address):  # noqa: F811
    page = browser.new_page(viewport={"width": 390, "height": 800})
    page.goto(alone(place(address)))
    shown(page)
    assert page.evaluate("document.documentElement.scrollWidth") <= 390
    film, player = (page.locator(part).bounding_box() for part in ("#film", "#player"))
    assert film["y"] + film["height"] <= player["y"]
    page.close()


def test_a_graphics_card_learns_what_python_learns(browser, address):  # noqa: F811
    """The same first numbers, points and noise. Here the card is imitated, which needs all of
    Chrome; a page on its own never uses such a card."""
    plan = {"steps": 130, "neurons": 16, "layers": 2, "batch": 32, "seed": 5}
    imitate = ["--enable-unsafe-webgpu", "--use-webgpu-adapter=swiftshader"]
    try:
        chrome = browser.browser_type.launch(channel="chrome", args=imitate)
    except Error:
        pytest.skip("Chrome is not installed")
    page = chrome.new_page()
    page.goto(alone(place(address)))
    assert page.evaluate("navigator.gpu.requestAdapter().then((card) => !!card)")
    ask = """async ([plan, imitated]) => {
        const { trainOnCard } = await import("/js/diffusion/card.js");
        const { post } = await import("/js/core/api.js"), steps = [];
        const job = await post("begin_diffusion", plan);
        const end = await trainOnCard(job, (step) => steps.push(step), () => false, imitated);
        return end && { ...end, seen: steps };
    }"""
    assert page.evaluate(ask, [plan, False]) is None
    found = page.evaluate(ask, [plan, True])
    chrome.close()
    right = Training(Plan(**plan))
    right.go_on(60)
    right = right.describe()
    assert found["state"] == "done" and found["seen"] == [100, 130]
    assert found["loss"] == pytest.approx(right["loss"], rel=1e-4)
    for mine, wanted in zip(found["moments"], right["moments"], strict=True):
        assert mine == pytest.approx(wanted, rel=1e-4)
