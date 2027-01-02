"""The projection slide: a digit that somebody writes finds its place among the recorded ones."""

import json
import re
from base64 import b64decode

import numpy as np
import pytest
from playwright.sync_api import expect
from test_intro_page import go, open_at, rests  # noqa: F401
from test_page import address, browser  # noqa: F401

from labs import dimensions
from tests.unit import record_slides as record

SLIDE, ROWS, K = 4, record.DIGITS, 5
KEPT = json.loads((record.FOLDER / "digits.json").read_text("utf-8"))
# One way to write every digit, as strokes in a square from 0 to 1.
STROKES = {
    "0": [".5 0 .15 .15 .02 .5 .18 .88 .5 1 .84 .85 .97 .5 .82 .13 .5 0"],
    "1": [".15 .25 .35 .12 .5 0 .5 .5 .5 1"],
    "2": [".05 .25 .25 .04 .6 0 .88 .18 .8 .42 .45 .7 .05 1", ".05 1 .5 .98 .98 1"],
    "3": [".05 .08 .45 0 .85 .12 .8 .35 .4 .47 .8 .56 .95 .78 .65 .98 .05 .92"],
    "4": [".6 0 .35 .32 .02 .68", ".02 .68 .5 .67 .98 .66", ".72 .32 .7 .65 .68 1"],
    "5": [
        ".9 .02 .5 .01 .2 .02",
        ".2 .02 .16 .22 .12 .44 .45 .36 .82 .48 .95 .7 .75 .94 .4 1 .04 .92",
    ],
    "6": [".75 0 .38 .2 .12 .52 .08 .8 .35 1 .72 .97 .92 .75 .72 .52 .38 .52 .12 .72"],
    "7": [".03 .03 .5 .02 .95 .03", ".95 .03 .65 .45 .38 1"],
    "8": [
        ".5 0 .15 .1 .12 .3 .45 .47 .85 .68 .85 .9 .5 1 .14 .9 .14 .7 .5 .48 .86 .28 .82 .08 .5 0"
    ],
    "9": [".88 .2 .55 0 .18 .1 .08 .33 .35 .5 .7 .44 .88 .2", ".88 .2 .88 .6 .8 1"],
}


def written(digit: str, wide=0.4, tall=0.6, left=0.3, top=0.2) -> list:
    """The strokes of a digit somewhere on the sheet."""
    found = []
    for stroke in STROKES[digit]:
        places = np.array(stroke.split(), float).reshape(-1, 2) * [wide, tall] + [left, top]
        found.append(places.round(3).tolist())
    return found


def unpacked(kept) -> np.ndarray:
    return np.frombuffer(b64decode(kept["values"]), dtype="<i2") / 32767 * kept["most"]


@pytest.fixture(scope="module")
def bare(browser, address):  # noqa: F811
    """A page with nothing on it, for the calculations alone."""
    page = browser.new_page()
    page.goto(f"{address}assets/intro/sine.json")
    yield page
    page.close()


@pytest.fixture(scope="module")
def data():
    kept = np.load(record.BACKEND / "services" / "data" / "digits.npz")
    return kept["dots"], kept["digit"]


@pytest.fixture
def slide(open_at):  # noqa: F811
    def at(size, method=None):
        page = open_at(size)
        go(page, SLIDE)
        rests(page, SLIDE)
        if method:
            page.evaluate(
                "(v) => document.querySelector(`[name=digits][value=${v}]`).click()", method
            )
        return page

    return at


def write(page, digit: str):
    """Writes with the mouse on the sheet of the slide."""
    box = page.locator(".pad .sheet").bounding_box()
    for stroke in written(digit):
        places = [(box["x"] + x * box["width"], box["y"] + y * box["height"]) for x, y in stroke]
        page.mouse.move(*places[0])
        page.mouse.down()
        for place in places[1:]:
            page.mouse.move(*place, steps=4)
        page.mouse.up()


def lines(page) -> dict:
    """The calculation: the value behind every line."""
    return page.evaluate(
        """() => Object.fromEntries([...document.querySelectorAll(".slide:not([inert]) .sum .line")]
            .map((one) => [one.dataset.key, one.querySelector("b").textContent]))"""
    )


def number(text: str) -> float:
    return float(text.replace("−", "-").removeprefix("Σ "))


def test_the_page_places_new_rows_as_the_backend_does(bare, data):
    dots, digit = data
    mean, ways, path = (unpacked(KEPT[name]) for name in ("mean", "ways", "path"))
    places = path[-2 * ROWS :].reshape(-1, 2)
    found = bare.evaluate(
        """async ({ rows, known, mean, ways, places, digit, k }) => {
            const live = await import("/js/intro/live/digits.js"), all = Float32Array.from(known);
            return rows.map((row) => {
                const near = live.nearest(row, all, k), { ties } = live.ties(near);
                return {
                    z: ways.map((way) => live.along(row, mean, way).sum),
                    near, ties, vote: live.vote(near, digit),
                    place: live.between(near, ties, places),
                };
            });
        }""",
        {
            "rows": dots[ROWS:].tolist(),
            "known": dots[:ROWS].ravel().tolist(),
            "mean": mean.tolist(),
            "ways": ways.reshape(2, 64).tolist(),
            "places": places.ravel().tolist(),
            "digit": KEPT["digit"],
            "k": K,
        },
    )
    x, new = dots[:ROWS] / 16.0, dots[ROWS:] / 16.0
    ways = dimensions.main_directions(x - x.mean(axis=0))
    flat = (x - x.mean(axis=0)) @ ways
    np.testing.assert_allclose(
        [one["z"] for one in found], (new - x.mean(axis=0)) @ ways, atol=1e-3
    )
    # The plane of the picture begins where the recorded run of UMAP does.
    assert KEPT["scale"] == pytest.approx(2 / flat.std(axis=0).max(), abs=1e-4)
    np.testing.assert_allclose(path[: 2 * ROWS].reshape(-1, 2), flat * KEPT["scale"], atol=1e-3)

    far = np.linalg.norm(new[:, None] - x[None], axis=2)
    order = np.argsort(far, axis=1, kind="stable")[:, :K]
    d = np.take_along_axis(far, order, axis=1)
    np.testing.assert_allclose([[n["d"] for n in one["near"]] for one in found], d, atol=1e-5)
    assert [[n["n"] for n in one["near"]] for one in found] == order.tolist()
    tied = np.array([one["ties"] for one in found])
    # The ties of a point add up to log2(k), as in the net that the backend lays out.
    np.testing.assert_allclose(tied.sum(axis=1), np.log2(K), atol=1e-6)
    np.testing.assert_allclose(tied[:, 0], 1)
    wide = (d[:, -1:] - d[:, :1]) / -np.log(tied[:, -1:])
    np.testing.assert_allclose(tied, np.exp(-(d - d[:, :1]) / wide), atol=1e-9)
    between = (tied[..., None] * places[order]).sum(axis=1) / tied.sum(axis=1)[:, None]
    np.testing.assert_allclose([one["place"] for one in found], between, atol=1e-6)
    # What most of them are. Of two with as many votes the one that is nearer.
    votes = (digit[order][..., None] == np.arange(10)).sum(axis=1)
    near = [
        next(n for n in digit[row] if v[n] == v.max()) for row, v in zip(order, votes, strict=True)
    ]
    assert [one["vote"]["what"] for one in found] == [str(n) for n in near]
    assert np.mean(near == digit[ROWS:]) > 0.9


def test_what_the_colours_of_k_say_is_true(bare, data):
    dots, _digit = data
    found = bare.evaluate(
        """async ([known, digit]) => {
            const { wrong } = await import("/js/intro/live/digits.js");
            return Array.from(wrong(Float32Array.from(known), digit, 15)).slice(1);
        }""",
        [dots[:ROWS].ravel().tolist(), KEPT["digit"]],
    )
    np.testing.assert_allclose(found, KEPT["wrong"], atol=1e-4)


def test_written_digits_are_made_like_the_data_and_named_right(bare, data):
    """Small, large and off the middle: it makes no difference, as with the forms of the NIST."""
    sizes = [(0.4, 0.6, 0.3, 0.2), (0.25, 0.4, 0.05, 0.1), (0.7, 0.9, 0.2, 0.05)]
    given = [[digit, written(digit, *size)] for digit in STROKES for size in sizes]
    found = bare.evaluate(
        """async ([given, known, digit]) => {
            const live = await import("/js/intro/live/digits.js"), rows = Float32Array.from(known);
            return given.map(([right, strokes]) => {
                const { pixels } = live.drawn(strokes), near = live.nearest(pixels, rows, 5);
                return { right, pixels: Array.from(pixels), what: live.vote(near, digit).what };
            });
        }""",
        [given, data[0][:ROWS].ravel().tolist(), KEPT["digit"]],
    )
    assert [one["what"] for one in found] == [one["right"] for one in found]
    for one in found:
        row = np.array(one["pixels"]).reshape(8, 8)
        assert row.max() <= 16 and 230 < row.sum() < 400
        assert row[0].any() and row[-1].any()


def test_a_written_digit_lands_among_the_others(slide):
    page = slide("desk")
    assert lines(page).keys() == {"apart"}
    write(page, "3")
    expect(page.locator("#told")).to_have_text("5 of 5 nearest are a 3")
    found = lines(page)
    assert list(found) == ["near", "ties", "y1", "y2"]
    assert number(found["ties"]) == pytest.approx(np.log2(5), abs=0.01)

    # Its projection is the sum that the lines tell.
    page.evaluate("document.querySelector('[name=digits][value=pca]').click()")
    expect(page.locator(".slide:not([inert]) .line[data-key=z1]")).to_be_visible()
    told = page.locator(".slide:not([inert]) .line[data-key=z1] small").inner_text()
    parts = [number(one.split()[0]) for one in told.split(" + ")]
    assert sum(parts) == pytest.approx(number(lines(page)["z1"]), abs=2e-3)
    assert len(lines(page)) == 5

    # With one neighbour more or less the sentence follows, and the change can be undone.
    near = page.locator(".slide:not([inert]) .setting[data-name=near] [type=number]")
    near.fill("1")
    near.press("Enter")
    expect(page.locator("#told")).to_have_text("The nearest is a 3")
    page.keyboard.press("Escape")
    page.locator(".slide:not([inert]) .past button", has_text="Undo").click()
    expect(page.locator("#told")).to_have_text("5 of 5 nearest are a 3")
    page.locator(".pad").get_by_role("button", name="Clear").click()
    expect(page.locator("#told")).to_have_text("PCA, the two main directions")


def test_single_pixels_move_the_dot_and_others_can_be_chosen(slide):
    page = slide("desk", "pca")
    write(page, "1")
    expect(page.locator(".slide:not([inert]) .line[data-key=z1]")).to_be_visible()
    before = number(lines(page)["z1"])
    box = page.locator(".pad .row").bounding_box()
    page.mouse.click(box["x"] + box["width"] * 0.19, box["y"] + box["height"] * 0.31)
    knob = page.locator(".slide:not([inert]) .setting[data-name^=pixel] [type=number]")
    expect(knob).to_have_value("16")
    clicked = number(lines(page)["z1"])
    assert clicked != before
    knob.fill("0")
    knob.press("Enter")
    page.wait_for_function(
        """(was) => document.querySelector(".slide:not([inert]) .line[data-key=z1] b")
            .textContent !== was""",
        arg=str(clicked).replace("-", "−"),
    )
    # The keys do the same as the mouse, and do not turn the slides.
    page.locator(".pad .row").focus()
    page.keyboard.press("ArrowRight")
    page.keyboard.press("Space")
    expect(page.locator("body")).to_have_attribute("data-part", str(SLIDE + 1))
    chosen = re.compile(r"Row 3, column 3: (0|16) of 16")
    expect(page.locator(".pad .row")).to_have_attribute("aria-label", chosen)

    # A click on one of the others shows its pixels and its neighbours instead.
    box = page.locator(".slide:not([inert]) .picture").bounding_box()
    said = page.locator(".pad figcaption").last
    for across in (0.3, 0.33, 0.36, 0.39, 0.42):
        page.mouse.click(box["x"] + across * box["width"], box["y"] + 0.5 * box["height"])
        page.wait_for_timeout(80)
        if said.inner_text().startswith("Digit"):
            break
    expect(said).to_contain_text("Digit")
    expect(page.locator("#told")).to_contain_text("nearest are")


def test_a_finger_writes_and_the_slide_stays(slide):
    page = slide("phone")
    sheet = page.locator(".pad .sheet")
    box = sheet.bounding_box()
    assert box["width"] >= 100 and box["x"] >= 0
    touch = page.context.new_cdp_session(page)
    for stroke in written("7"):
        for k, (x, y) in enumerate(stroke):
            point = {"x": box["x"] + x * box["width"], "y": box["y"] + y * box["height"]}
            kind = "touchMove" if k else "touchStart"
            touch.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": [point]})
        touch.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
    expect(page.locator("#told")).to_contain_text("nearest are a 7")
    expect(page.locator("body")).to_have_attribute("data-part", str(SLIDE + 1))
