"""The introduction: slides that a finger, a wheel or a key moves, each with a live picture."""

import re

import pytest
from playwright.sync_api import expect
from test_page import address, browser  # noqa: F401

from tests.unit.record_intro import fitted

DESKS = {"desk": (1440, 900), "low": (1180, 680)}
PHONES = {"tablet": (820, 1100), "phone": (412, 780), "small": (360, 640), "side": (844, 390)}
SIZES = DESKS | PHONES
LAST = 9


def open_intro(browser, address, size, motion="reduce"):  # noqa: F811
    touch = size in PHONES.values()
    context = browser.new_context(
        viewport=dict(zip(("width", "height"), size, strict=True)),
        is_mobile=touch,
        has_touch=touch,
        reduced_motion=motion,
    )
    page = context.new_page()
    page.problems = []
    page.on("pageerror", lambda error: page.problems.append(str(error)))
    page.on("console", lambda one: one.type == "error" and page.problems.append(one.text))
    page.goto(f"{address}intro.html")
    expect(page.locator("body")).to_have_attribute("data-ready", "", timeout=30_000)
    return page


@pytest.fixture
def open_at(browser, address):  # noqa: F811
    pages = []

    def at(size, motion="reduce"):
        pages.append(open_intro(browser, address, SIZES[size], motion))
        return pages[-1]

    yield at
    for page in pages:
        assert not page.problems
        page.context.close()


def rests(page, part):
    """Waits until a slide fills the window and its picture is there."""
    expect(page.locator("body")).to_have_attribute("data-part", str(part + 1))
    page.wait_for_function(
        """(k) => {
            const slide = document.getElementById("deck").children[k];
            const { left, width } = slide.getBoundingClientRect(), drawn = "drawn" in slide.dataset;
            return Math.abs(left) < 1 && Math.abs(width - innerWidth) < 1 && drawn;
        }""",
        arg=part,
    )


def go(page, part):
    page.evaluate("(k) => document.querySelectorAll('#marks button')[k].click()", part)
    rests(page, part)


def swipe(page, far):
    """A finger that moves to the left by so many pixels, or to the right if they are negative."""
    size, session = page.viewport_size, page.context.new_cdp_session(page)
    x, y = size["width"] * (0.85 if far > 0 else 0.15), size["height"] * 0.45

    def finger(kind, *points):
        places = [{"x": at, "y": y} for at in points]
        session.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": places})

    finger("touchStart", x)
    for step in range(1, 13):
        finger("touchMove", x - far * step / 12)
        page.wait_for_timeout(16)
    finger("touchEnd")
    session.detach()


@pytest.mark.parametrize("size", SIZES)
def test_every_slide_fits_the_window(open_at, size):
    page = open_at(size)
    for part in range(LAST + 1):
        if part:
            page.locator("#next").click()
        rests(page, part)
        found = (
            page.locator("#deck > section")
            .nth(part)
            .evaluate(
                """(one) => {
                const box = (e) => e.getBoundingClientRect().toJSON();
                const words = one.querySelector(".words");
                // Below the sliders of a slide that calculates, the panel can be moved.
                const bench = words.querySelector(".bench");
                const seen = bench ? "h1, h2, .chips, .actions, .knobs" : ".words > *";
                return {
                    picture: box(one.querySelector(".picture")),
                    words: [...words.querySelectorAll(seen)].map(box),
                    hidden: words.scrollHeight - words.clientHeight,
                    above: box(document.querySelector(".top")).bottom,
                    below: box(document.getElementById("turn")).top,
                    wide: document.documentElement.scrollWidth - innerWidth,
                };
            }"""
            )
        )
        picture, words = found["picture"], found["words"]
        assert found["wide"] <= 0, part
        assert picture["width"] > 300 and picture["height"] > 200, part
        side = all(one["right"] <= picture["left"] + 1 for one in words)
        assert side or min(one["top"] for one in words) >= picture["bottom"] - 1, part
        assert min(one["top"] for one in words) >= found["above"] - 1, part
        assert max(one["bottom"] for one in words) <= found["below"] + 1, part
        assert size != "desk" or found["hidden"] <= 1, part
    expect(page.locator("#next")).to_be_disabled()


@pytest.mark.parametrize("size", PHONES)
def test_a_finger_moves_one_slide_sideways(open_at, size):
    page = open_at(size, "no-preference")
    wide = page.viewport_size["width"]
    for part in range(1, LAST + 1):
        swipe(page, wide * 0.55)
        rests(page, part)
    swipe(page, -wide * 0.55)
    rests(page, LAST - 1)


def test_the_wheel_the_keys_and_the_mouse_turn_one_slide(open_at):
    page = open_at("desk")
    # The pictures ahead are made first: without a graphics chip that holds the events back.
    page.locator("#deck > section").nth(1).and_(page.locator("[data-drawn]")).wait_for(
        state="attached"
    )
    page.wait_for_timeout(1500)
    # Beside the picture, which has the wheel and the mouse for itself.
    page.mouse.move(420, 200)
    # One turn of the hand sends many events, and all of them are one slide.
    for _ in range(6):
        page.mouse.wheel(0, 60)
    rests(page, 1)
    page.wait_for_timeout(700)
    page.mouse.wheel(0, 100)
    rests(page, 2)
    page.keyboard.press("ArrowRight")
    rests(page, 3)
    page.mouse.down()
    page.mouse.move(120, 210, steps=6)
    page.mouse.up()
    rests(page, 4)
    page.keyboard.press("ArrowLeft")
    rests(page, 3)
    # Inside a choice the arrow keys choose, unless the mouse has made it.
    page.keyboard.press("Tab")
    page.locator("input[value=density]").focus()
    page.keyboard.press("ArrowLeft")
    expect(page.locator("input[value=mixture]")).to_be_checked()
    rests(page, 3)
    page.locator("input[value=means] + span").click()
    page.keyboard.press("ArrowRight")
    rests(page, 4)
    page.locator("#marks").get_by_role("button", name="Overview").click()
    rests(page, 0)
    expect(page.locator("#back")).to_be_disabled()


CHOICES = {
    1: ("shifted", "line"),
    2: ("circles", "squares"),
    3: ("means", "mixture"),
    4: ("pca", "umap"),
}


@pytest.mark.parametrize("part", CHOICES)
def test_a_picture_follows_a_choice(open_at, part):
    page = open_at("phone")
    go(page, part)
    seen = []
    drawn = "(k) => document.querySelectorAll('.picture')[k].querySelector('canvas').toDataURL()"
    for choice in (None, *CHOICES[part]):
        if choice:
            page.locator(f"input[value={choice}] + span").tap()
            page.wait_for_timeout(200)
        seen.append((page.evaluate(drawn, part), page.locator("#told").inner_text()))
    assert len({picture for picture, _ in seen}) >= 3 - (part == 4)
    assert len({told for _, told in seen}) >= 3 - (part == 4)


def test_every_picture_has_something_on_it(open_at):
    page = open_at("desk")
    for part in range(1, LAST):
        go(page, part)
        inked = page.evaluate(
            """(k) => {
                const sheet = document.querySelectorAll(".picture")[k].querySelector("canvas");
                const { width, height } = sheet;
                const { data } = sheet.getContext("2d").getImageData(0, 0, width, height);
                let count = 0;
                for (let n = 3; n < data.length; n += 4) count += data[n] > 60;
                return count / (data.length / 4);
            }""",
            part,
        )
        assert inked > 0.004, part


DRAWN = "(k) => document.querySelectorAll('.picture')[k].querySelector('canvas').toDataURL()"
LIVE = [0, 1, 2, 3, 4, 5, 7, 8]


# The part of the pixels that look different from a picture before, and where they lie.
UNLIKE = """async ([k, url]) => {
    const canvas = document.querySelectorAll('.picture')[k].querySelector('canvas');
    const { width, height } = canvas, before = new Image();
    before.src = url;
    await before.decode();
    const pixels = (one) => {
        const pen = new OffscreenCanvas(width, height).getContext('2d');
        pen.drawImage(one, 0, 0);
        return pen.getImageData(0, 0, width, height).data;
    };
    const a = pixels(before), b = pixels(canvas), x = [], y = [];
    for (let i = 0; i < a.length; i += 4) {
        if ([0, 1, 2, 3].every((j) => Math.abs(a[i + j] - b[i + j]) <= 48)) continue;
        x.push((i / 4) % width);
        y.push(Math.floor(i / 4 / width));
    }
    const ends = (all) => all.reduce(([a, b], v) => [Math.min(a, v), Math.max(b, v)], [1e9, 0]);
    return { share: x.length / width / height, across: ends(x), down: ends(y) };
}"""


def looks_like(page, part, before):
    """Waits until a picture looks as it did before. A browser may draw the edges of the dots with
    another shade the next time, so the two are not always the same file."""
    for _ in range(50):
        found = page.evaluate(UNLIKE, [part, before])
        if found["share"] < 0.001:
            return
        page.wait_for_timeout(200)
    raise AssertionError(f"The picture is another one: {found}")


def drawn_anew(page, part, *before):
    """The picture, as soon as it is none of those before. A slow machine draws it later."""
    page.wait_for_function(f"([k, old]) => !old.includes(({DRAWN})(k))", arg=[part, before])
    return page.evaluate(DRAWN, part)


def held(page, part):
    """The middle of a picture, and its key that brings the front view back."""
    box = page.locator(".picture").nth(part).bounding_box()
    back = page.locator("#deck > section").nth(part).get_by_role("button", name="Front view")
    return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, back


@pytest.mark.parametrize("part", LIVE[1:])
def test_a_picture_is_turned_and_brought_nearer(open_at, part):
    page = open_at("desk")
    go(page, part)
    x, y, back = held(page, part)
    front = page.evaluate(DRAWN, part)
    expect(back).to_be_hidden()
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 90, y + 20, steps=5)
    page.mouse.up()
    expect(back).to_be_visible()
    turned = drawn_anew(page, part, front)
    assert page.evaluate(UNLIKE, [part, front])["share"] > 0.01
    page.mouse.wheel(0, -200)
    drawn_anew(page, part, front, turned)
    # The slide stays, and the front view is the picture from before.
    rests(page, part)
    back.click()
    expect(back).to_be_hidden()
    page.mouse.move(5, 300)
    looks_like(page, part, front)


def test_the_surface_is_held_with_the_mouse_and_the_keys(open_at):
    page = open_at("desk")
    x, y, back = held(page, 0)
    cost = page.locator(".picture .labels .axis").last
    before = cost.evaluate("(one) => one.style.transform")
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 120, y, steps=4)
    page.mouse.up()
    expect(back).to_be_visible()
    assert cost.evaluate("(one) => one.style.transform") != before
    page.keyboard.press("0")
    expect(back).to_be_hidden()
    for key in ("+", "Shift+ArrowLeft", "Shift+ArrowUp"):
        page.keyboard.press(key)
        expect(back).to_be_visible()
        page.keyboard.press("0")
        expect(back).to_be_hidden()
    rests(page, 0)


def test_what_is_under_the_pointer_stays_there(open_at):
    page = open_at("desk")
    go(page, 1)
    x, y, _ = held(page, 1)
    page.mouse.move(x + 150, y - 90)
    place = page.locator(".picture").nth(1).locator(".place")
    before = [float(one) for one in re.findall(r"-?[0-9.]+", place.inner_text().replace("−", "-"))]
    assert len(before) == 2
    page.mouse.wheel(0, -250)
    page.wait_for_timeout(100)
    page.mouse.move(x + 151, y - 90)
    after = [float(one) for one in re.findall(r"-?[0-9.]+", place.inner_text().replace("−", "-"))]
    assert after == pytest.approx(before, abs=0.03)


@pytest.mark.parametrize("part", [0, 2, 7])
def test_two_fingers_turn_and_zoom_a_picture(open_at, part):
    page = open_at("phone", "no-preference")
    go(page, part)
    x, y, back = held(page, part)
    session = page.context.new_cdp_session(page)

    def fingers(kind, *places):
        points = [{"x": a, "y": b, "id": k} for k, (a, b) in enumerate(places)]
        session.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": points})

    fingers("touchStart", (x - 30, y), (x + 30, y))
    for step in range(1, 9):
        fingers("touchMove", (x - 30 - 4 * step, y - 3 * step), (x + 30 + 8 * step, y - 3 * step))
        page.wait_for_timeout(16)
    fingers("touchEnd")
    expect(back).to_be_visible()
    rests(page, part)
    back.tap()
    expect(back).to_be_hidden()
    assert page.evaluate("visualViewport.scale") == 1


def test_a_dot_of_the_comparison_tells_its_error(open_at):
    page = open_at("desk")
    go(page, 6)
    found = page.evaluate(
        """async () => {
            const { compared } = await (await fetch("/assets/intro/sine.json")).json();
            const frame = document.querySelectorAll(".picture")[6], said = new Set();
            const pen = CanvasRenderingContext2D.prototype, before = pen.fillText;
            pen.fillText = function (text, ...rest) {
                if (/, fold \\d: /.test(text)) said.add(text);
                return before.call(this, text, ...rest);
            };
            const { left, top, width, height } = frame.getBoundingClientRect();
            for (let y = 60; y < height; y += 12) for (let x = 250; x < width; x += 12)
                frame.dispatchEvent(new PointerEvent("pointermove",
                    { clientX: left + x, clientY: top + y }));
            pen.fillText = before;
            const all = compared.folds.flatMap(({ label, errors }) =>
                errors.map((v, n) => `${label || "a sin(b x)"}, fold ${n + 1}: ${v.toFixed(3)}`));
            return [[...said].filter((one) => !all.includes(one)), said.size, all.length];
        }"""
    )
    assert not found[0] and found[1] > 0.6 * found[2]


def test_the_page_calculates_as_the_lab_does(open_at):
    far = open_at("desk").evaluate(
        """async () => {
            const { COSTS, MODELS } = await import("/js/intro/models.js");
            const data = await (await fetch("/assets/intro/sine.json")).json();
            let most = 0;
            for (const [name, run] of Object.entries(data.bench)) {
                const [kind, model, cost] = name.split(" "), w = run.path.at(-1);
                for (const [part, list] of [["t", run.cost], ["v", run.valid]]) {
                    const all = data.x.flatMap((x, k) => data.parts[k] !== part ? [] :
                        [COSTS[cost](MODELS[model].predict(w, x) - data.y[kind][k])]);
                    const mean = all.reduce((a, b) => a + b, 0) / all.length;
                    most = Math.max(most, Math.abs(mean - list.at(-1)));
                }
            }
            return most;
        }"""
    )
    assert far < 2e-3


def test_a_picture_plays_and_its_bar_has_the_colours_of_the_run(open_at):
    page = open_at("phone", "no-preference")
    go(page, 2)
    bar, play = page.locator("#time"), page.locator("#play")
    expect(bar).to_have_class("course")
    assert bar.get_attribute("title").startswith("Colour of the bar: ")
    page.wait_for_function("document.getElementById('time').value > 40")
    play.tap()
    expect(play).to_have_attribute("aria-label", "Play")
    told = page.locator("#told").inner_text()
    page.wait_for_timeout(500)
    assert page.locator("#told").inner_text() == told
    # The bar moves the picture, and nothing plays then.
    bar.evaluate("(one) => { one.value = 1000; one.dispatchEvent(new Event('input')); }")
    expect(page.locator("#told")).to_contain_text("Epoch 300")
    bar.evaluate("(one) => { one.value = 800; one.dispatchEvent(new Event('input')); }")
    play.tap()
    expect(page.locator("#told")).to_contain_text("Epoch 300", timeout=20_000)
    # No slide turns by itself.
    page.wait_for_timeout(1500)
    rests(page, 2)


def test_the_first_picture_is_a_map_without_webgl(browser, address):  # noqa: F811
    page = browser.new_context(viewport={"width": 412, "height": 780}).new_page()
    page.add_init_script(
        """const before = HTMLCanvasElement.prototype.getContext;
        HTMLCanvasElement.prototype.getContext = function (kind, ...rest) {
            return kind.startsWith("webgl") ? null : before.call(this, kind, ...rest);
        };"""
    )
    page.goto(f"{address}intro.html")
    expect(page.locator("body")).to_have_attribute("data-ready", "", timeout=30_000)
    expect(page.locator(".picture canvas").first).to_be_visible()
    expect(page.locator("#message")).to_be_empty()
    colours = page.evaluate(
        """() => {
            const sheet = document.querySelector(".picture canvas"), { width, height } = sheet;
            const pen = sheet.getContext("2d"), row = Math.round(height * 0.32);
            const { data } = pen.getImageData(0, row, width, 1);
            return new Set(Array.from({ length: width }, (_, n) => data[4 * n] >> 4)).size;
        }"""
    )
    assert colours > 5
    page.context.close()


@pytest.mark.parametrize("size", ["desk", "phone"])
def test_the_lab_is_one_press_away_from_every_slide(open_at, size):
    page = open_at(size)
    go(page, 5)
    page.get_by_role("link", name="Open the lab").first.click()
    expect(page).to_have_url(re.compile(r"/playground\.html"))


def test_the_bare_address_leads_there_once(browser, address):  # noqa: F811
    page = browser.new_context().new_page()
    page.goto(address)
    expect(page).to_have_url(re.compile("intro.html$"))
    expect(page.locator("body")).to_have_attribute("data-part", "1")
    page.goto(address)
    expect(page).to_have_url(re.compile(r"/playground\.html(#.*)?$"))
    page.wait_for_function("!document.body.hasAttribute('aria-busy')")
    page.context.close()


@pytest.mark.parametrize("size", ["desk", "phone"])
def test_first_visit_experiment_controls(browser, address, size):  # noqa: F811
    width, height = SIZES[size]
    with browser.new_context(
        viewport={"width": width, "height": height},
        has_touch=size == "phone",
        is_mobile=size == "phone",
        reduced_motion="reduce",
    ) as context:
        page = context.new_page()
        page.goto(address)
        expect(page).to_have_url(re.compile("intro.html$"))
        page.locator("#next").click()
        rests(page, 1)
        sample = page.locator('select[name="sample"]')
        loss = page.locator('select[name="loss"]')
        pictures = set()
        for kind, cost in [("clean", "squared"), ("outliers", "squared"), ("outliers", "absolute")]:
            sample.select_option(kind)
            loss.select_option(cost)
            page.locator("#time").focus()
            page.keyboard.press("End")
            expected = fitted(kind, "sine", cost, [1, 1.2])["cost"][-1]
            shown = page.locator("#told").inner_text().split("cost ")[-1]
            assert float(shown) == pytest.approx(expected, rel=0.01, abs=0.0005)
            pictures.add(
                page.locator('[data-show="formula"] canvas').evaluate("c => c.toDataURL()")
            )
        assert len(pictures) == 3

        go(page, 5)
        errors = context.request.get(f"{address}assets/intro/spring.json").json()["off"]
        pictures.clear()
        for mode in ["plain", "physics"]:
            page.get_by_label("Equation constraint").select_option(mode)
            page.locator("#time").focus()
            page.keyboard.press("End")
            shown = page.locator("#told").inner_text().split(": ")[-1]
            assert float(shown) == pytest.approx(errors[mode][-1], rel=0.05)
            pictures.add(page.locator('[data-show="spring"] canvas').evaluate("c => c.toDataURL()"))
        assert len(pictures) == 2
        page.locator(".top .open").click()
        expect(page).to_have_url(re.compile(r"playground\.html"))
