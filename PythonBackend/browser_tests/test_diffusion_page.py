"""The page on which a diffusion model turns noise into a shape."""

import json
import time
from base64 import b64decode
from urllib.parse import quote, unquote

import numpy as np
import pytest
from playwright.sync_api import expect
from test_page import address, browser  # noqa: F401

from services import diffusion_jobs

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
    if page.get_by_role("button", name="Pause").count():
        page.get_by_role("button", name="Pause").click()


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
    page.goto(place(address))
    shown(page)
    yield page
    page.close()
    assert not problems


def test_the_page_shows_the_numbers_of_the_walk(page, address):  # noqa: F811
    plan = plan_of(page)
    job = page.request.post(f"{address}train_diffusion", data=plan).json()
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
    assert float(fact(page, "Distance in this step")) == pytest.approx(
        walk["distance"][20], rel=6e-3
    )
    # An earlier moment of the training shows the walk of that network.
    page.locator("#strip button").nth(2).click()
    expect(page.locator("#moment-text")).to_have_text(f"{job['moments'][2]['step']} steps")
    assert float(fact(page, "Loss, own points")) == pytest.approx(
        job["moments"][2]["loss_own"], rel=1e-3
    )


def test_points_only_ever_stand_at_calculated_places(page, address):  # noqa: F811
    plan = plan_of(page)
    job = page.request.post(f"{address}train_diffusion", data=plan).json()
    asked = plan | {"id": job["id"], "moment": 7}
    walk = page.request.post(f"{address}walk_diffusion", data=asked).json()
    path = np.frombuffer(b64decode(walk["path"]), "<f4").reshape(41, 300, 2)
    # Everything the page draws goes through setFrame, which gets hold of the places here.
    page.evaluate(
        """async () => { const { Cloud } = await import('./cloud.js');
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
    page.get_by_label("Method").select_option("ddpm")
    page.wait_for_function("location.hash.includes('ddpm')")
    shown(page)
    assert "walk_diffusion" in asked and "train_diffusion" not in asked


def test_a_long_training_can_be_stopped(browser, address, monkeypatch):  # noqa: F811
    def slow(plan, onstep, onmoment):
        # Takes minutes on any computer.
        return train(plan, lambda *step: time.sleep(0.05) or onstep(*step), onmoment)

    train = diffusion_jobs.train
    monkeypatch.setattr(diffusion_jobs, "train", slow)
    page = browser.new_page()
    page.goto(place(address, steps=10_000))
    page.get_by_role("button", name="Stop").click(timeout=30_000)
    shown(page)
    expect(page.locator("#learning")).to_be_hidden()
    assert 1 <= page.locator("#strip button").count() < 8
    page.close()


@pytest.mark.parametrize(
    ("example", "says"),
    [
        ("Out of noise, a heart", "As close to the real points"),
        ("Learned by heart", "by heart"),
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
    page.get_by_role("tab", name="Distance on the way").click()
    assert page.locator("#distance path").count() >= 1
    expect(page.locator("#message")).to_be_empty()


def test_keys_step_through_the_walk(page):
    go_to(page, 10)
    page.locator("#facts").click()
    page.keyboard.press("ArrowRight")
    expect(page.locator("#now")).to_contain_text("t = 29 ")
    page.keyboard.press("r")
    expect(page.locator("#now")).to_contain_text("t = 40 ")


def test_picture_and_video_can_be_saved(page):
    with page.expect_download() as picture:
        page.get_by_role("button", name="Picture").click()
    assert picture.value.suggested_filename == "diffusion.png"
    with page.expect_download(timeout=60_000) as video:
        page.get_by_role("button", name="Save as video").click()
    assert video.value.path().stat().st_size > 10_000
    expect(page.get_by_role("button", name="Save as video")).to_be_enabled()


def test_small_screens_do_not_scroll_sideways(browser, address):  # noqa: F811
    page = browser.new_page(viewport={"width": 390, "height": 800})
    page.goto(place(address))
    shown(page)
    assert page.evaluate("document.documentElement.scrollWidth") <= 390
    page.close()
