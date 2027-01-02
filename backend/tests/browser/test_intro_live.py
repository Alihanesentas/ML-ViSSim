"""The pictures of the introduction that somebody changes: what is new is calculated in the page."""

import json

import pytest
from playwright.sync_api import expect
from test_intro_page import DRAWN, go, open_at, rests  # noqa: F401
from test_page import address, browser  # noqa: F401

SURFACE, FORMULA, NETWORK, CLUSTERS, DIGITS, SPRING, NOISE, ANTS = 0, 1, 2, 3, 4, 5, 7, 8
CLICKS, DRAGS = [NETWORK, CLUSTERS, NOISE], [FORMULA, CLUSTERS, SPRING, ANTS]

# Loads what the slides play, and the methods of the page.
LOADED = """
    const live = await import("/js/intro/live.js");
    const { MODELS, rowsOf } = await import("/js/intro/models.js");
    const { unpacked } = await import("/js/intro/picture.js");
    const kept = async (name) => (await fetch(`/assets/intro/${name}.json`)).json();
    const off = (a, b) => Math.max(...Array.from(a, (v, k) => Math.abs(v - b[k])));
"""

# Something in a picture that can be taken: the first place where the pointer shows it.
HANDLE = """(k) => {
    const frame = document.querySelectorAll(".picture")[k], box = frame.getBoundingClientRect();
    for (let y = 0.25; y < 0.9; y += 0.01) for (let x = 0.94; x > 0.1; x -= 0.01) {
        const at = { clientX: box.left + x * box.width, clientY: box.top + y * box.height };
        frame.dispatchEvent(new PointerEvent("pointermove", { ...at, pointerType: "mouse" }));
        if (frame.hasAttribute("data-over")) return [at.clientX, at.clientY];
    }
}"""


def reset_of(page, part):
    return page.locator("#deck > section").nth(part).get_by_role("button", name="Reset")


def middle(page, part, right=0.0, down=0.0):
    """A place of a picture, so many parts of its size away from its middle."""
    box = page.locator(".picture").nth(part).bounding_box()
    return box["x"] + box["width"] * (0.5 + right), box["y"] + box["height"] * (0.5 + down)


def choose(page, part):
    """Goes to a slide. The centres that can be dragged belong to k-means."""
    go(page, part)
    if part == CLUSTERS:
        page.locator("input[value=means] + span").click()
        page.wait_for_timeout(200)


def drawn(page, part):
    page.wait_for_timeout(120)
    return page.evaluate(DRAWN, part)


def test_the_page_goes_the_same_steps_as_the_lab(open_at):  # noqa: F811
    far = open_at("desk").evaluate(
        f"""async () => {{ {LOADED}
            const sine = await kept("sine"), rows = rowsOf(sine, "clean", "t"), far = {{}};
            const {{ predict }} = MODELS.sine, [adam, flock] = sine.surface.runs;
            const last = adam.path.length - 1;
            const mine = live.descend(rows, "sine", predict, adam.path[0], last);
            far.adam = off(mine.path.flat(), adam.path.flat());
            const birds = live.swarm(rows, "sine", predict, adam.path[0], last);
            far.swarm = Math.abs(birds.cost.at(-1) - flock.cost.at(-1));

            const clusters = await kept("clusters"), {{ points, density }} = clusters;
            const groups = live.groupsOf(points, density.near, density.enough);
            far.density = off(groups.events.flat(), density.events.flat());
            const nearest = (all, x, y) => all.map(([a, b], k) => [Math.hypot(a - x, b - y), k])
                .sort((a, b) => a[0] - b[0])[0][1];
            let centres = clusters.means[0].centres, mixture = clusters.mixture[0];
            for (const {{ did }} of clusters.means)
                if (did === "move") centres = live.centresOf(points, centres, nearest);
            far.means = off(centres.flat(), clusters.means.at(-1).centres.flat());
            for (let k = 0; k < 300; k++) mixture = live.gaussiansOf(points, mixture);
            far.mixture = off(mixture.centres.flat(), clusters.mixture.at(-1).centres.flat());

            const spring = await kept("spring"), {{ t, steps, seen, places, start }} = spring;
            for (const name of ["plain", "physics"]) {{
                const loss = live.springLoss(seen, places, name === "physics");
                const guesses = unpacked(spring.guesses[name]), long = t.length;
                const thetas = live.lbfgs(loss, start, steps);
                const at = (k) => off(t.map((x) => live.springAt(thetas[k], loss, x)),
                    guesses.subarray(k * long, (k + 1) * long));
                far[name + " early"] = Math.max(...[0, 3, 6, 9].map(at));
                if (name === "physics") far[name] = at(steps.length - 1);
            }}

            const noise = await kept("noise"), way = unpacked(noise.path), many = 2 * noise.count;
            const numbers = unpacked(noise.network.numbers);
            const walk = live.walked({{ ...noise.network, numbers }}, way.slice(0, 200));
            far.walk = Math.max(...walk.map((now, k) => off(now, way.subarray(k * many))));
            return far;
        }}"""
    )
    near = {
        "adam": 2e-3,
        "swarm": 1e-4,
        "density": 0,
        "means": 2e-3,
        "mixture": 5e-3,
        "plain early": 0.02,
        "physics early": 0.02,
        "physics": 0.02,
        "walk": 0.05,
    }
    assert all(far[name] <= most for name, most in near.items()), json.dumps(far)


def test_a_network_and_a_colony_get_as_far_as_those_of_the_lab(open_at):  # noqa: F811
    found = open_at("desk").evaluate(
        f"""async () => {{ {LOADED}
            const {{ networkOf }} = await import("/js/intro/shows/network.js");
            const {{ sizes, x, y, path, epochs }} = (await kept("network")).circles;
            const weights = Float64Array.from(unpacked(path).subarray(0, 33));
            const learn = live.learner(sizes, x, y, weights, 0.02);
            for (let k = 0; k < epochs.at(-1); k++) learn();
            const says = networkOf(sizes, Float32Array.from(weights));
            const right = x.filter((one, n) => (says(...one) > 0) === (y[n] === 1)).length;

            const {{ cities, frames }} = await kept("ants"), ants = live.colony(cities);
            while (ants.tours < frames.at(-1).tours) ants.round();
            const far = ([a, b], [c, d]) => Math.hypot(a - c, b - d), {{ tour }} = frames.at(-1);
            const best = tour.slice(1).reduce((sum, a, k) =>
                sum + far(cities[a], cities[tour[k]]), 0);
            return [right / x.length, ants.tall / best, new Set(ants.best).size, ants.rough / best];
        }}"""
    )
    right, longer, visited, rough = found
    assert right > 0.97 and visited == 52
    assert 0.999 < longer < 1.05 < rough


@pytest.mark.parametrize("part", CLICKS)
def test_a_click_adds_points(open_at, part):  # noqa: F811
    page = open_at("desk")
    go(page, part)
    expect(reset_of(page, part)).to_be_hidden()
    before, told = drawn(page, part), page.locator("#told").inner_text()
    page.mouse.click(*middle(page, part, 0.1, 0.05))
    expect(reset_of(page, part)).to_be_visible()
    after = drawn(page, part)
    assert after != before
    if part == NETWORK:
        expect(page.locator("#told")).to_contain_text("of 301 points right")
    # Another one comes on top of it, and the way back leads to the recorded run.
    page.mouse.click(*middle(page, part, -0.1, 0.1))
    assert drawn(page, part) not in (before, after)
    reset_of(page, part).click()
    expect(reset_of(page, part)).to_be_hidden()
    assert drawn(page, part) == before and page.locator("#told").inner_text() == told
    rests(page, part)


@pytest.mark.parametrize("size", ["desk", "phone"])
def test_both_methods_start_where_the_surface_is_pressed(open_at, size):  # noqa: F811
    page = open_at(size)
    told = page.locator("#told")
    before = told.inner_text()
    place = middle(page, SURFACE, 0.03, 0.02)
    page.mouse.click(*place) if size == "desk" else page.touchscreen.tap(*place)
    expect(reset_of(page, SURFACE)).to_be_visible()
    expect(told).not_to_have_text(before)
    # The swarm finds the lowest place from there too.
    assert before.split("swarm ")[1] == told.inner_text().split("swarm ")[1]
    reset_of(page, SURFACE).click()
    expect(told).to_have_text(before)


@pytest.mark.parametrize("part", DRAGS)
def test_a_thing_is_dragged_and_the_result_follows(open_at, part):  # noqa: F811
    page = open_at("desk")
    choose(page, part)
    page.mouse.move(3, 300)
    before, told = drawn(page, part), page.locator("#told").inner_text()
    x, y = page.evaluate(HANDLE, part)
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x - 70, y + 60, steps=6)
    held = drawn(page, part)
    page.mouse.up()
    expect(reset_of(page, part)).to_be_visible()
    # The picture has not been turned.
    back = page.locator("#deck > section").nth(part).get_by_role("button", name="Front view")
    expect(back).to_be_hidden()
    assert held != before and drawn(page, part) != before
    if part != CLUSTERS:
        expect(page.locator("#told")).not_to_have_text(told)
    reset_of(page, part).click()
    page.mouse.move(3, 300)
    assert drawn(page, part) == before


def test_a_digit_shows_its_nearest_ones(open_at):  # noqa: F811
    page = open_at("desk")
    go(page, DIGITS)
    before = drawn(page, DIGITS)
    place = page.evaluate(
        """(k) => {
            const canvas = document.querySelectorAll(".picture")[k].querySelector("canvas");
            const { width, height } = canvas;
            const all = canvas.getContext("2d").getImageData(0, 0, width, height).data;
            const box = canvas.getBoundingClientRect();
            for (let n = Math.floor(height / 2) * width; n < width * height; n++)
                if (all[4 * n + 3] > 200) return [
                    box.left + ((n % width) * box.width) / width,
                    box.top + (Math.floor(n / width) * box.height) / height];
        }""",
        DIGITS,
    )
    page.mouse.move(*place)
    assert drawn(page, DIGITS) != before
    page.mouse.move(3, 300)
    assert drawn(page, DIGITS) == before


def finger(page, *places, rest=0):
    """A finger that goes from place to place, after it has rested on the first one."""
    session = page.context.new_cdp_session(page)

    def touch(kind, *at):
        points = [{"x": x, "y": y} for x, y in at]
        session.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": points})

    touch("touchStart", places[0])
    page.wait_for_timeout(rest)
    for (x0, y0), (x1, y1) in zip(places, places[1:], strict=False):
        for step in range(1, 11):
            touch("touchMove", (x0 + (x1 - x0) * step / 10, y0 + (y1 - y0) * step / 10))
            page.wait_for_timeout(16)
    touch("touchEnd")
    session.detach()


@pytest.mark.parametrize("part", DRAGS)
def test_a_finger_takes_a_thing_but_a_swipe_turns_the_slide(open_at, part):  # noqa: F811
    page = open_at("phone")
    choose(page, part)
    x, y = page.evaluate(HANDLE, part)
    # Sideways over the same thing: the next slide.
    finger(page, (x, y), (10, y))
    rests(page, part + 1)
    expect(reset_of(page, part)).to_be_hidden()
    go(page, part)
    page.wait_for_timeout(300)
    x, y = page.evaluate(HANDLE, part)
    finger(page, (x, y), (x - 4, y + 70))
    expect(reset_of(page, part)).to_be_visible()
    rests(page, part)
    # After a short rest the thing also goes sideways.
    reset_of(page, part).tap()
    expect(reset_of(page, part)).to_be_hidden()
    page.wait_for_timeout(300)
    x, y = page.evaluate(HANDLE, part)
    finger(page, (x, y), (x - 120, y), rest=260)
    expect(reset_of(page, part)).to_be_visible()
    rests(page, part)


def test_a_tap_adds_points_on_a_phone(open_at):  # noqa: F811
    page = open_at("phone")
    go(page, NETWORK)
    page.touchscreen.tap(*middle(page, NETWORK, 0.05, 0.1))
    expect(page.locator("#told")).to_contain_text("of 301 points right")
    rests(page, NETWORK)


def test_a_turned_picture_takes_points_too(open_at):  # noqa: F811
    page = open_at("desk")
    go(page, NETWORK)
    x, y = middle(page, NETWORK, 0.02, 0.05)
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 60, y + 30, steps=5)
    page.mouse.up()
    expect(reset_of(page, NETWORK)).to_be_hidden()
    page.mouse.click(x, y)
    expect(page.locator("#told")).to_contain_text("of 301 points right")


def test_every_picture_says_what_can_be_done(open_at):  # noqa: F811
    words = ["Click a place", "Drag the points", "Click to add a point", "Click to add points"]
    words += ["Point at a digit", "Drag a measurement", "Point at a dot"]
    words += ["Click to drop more points", "Drag a city"]
    page = open_at("desk")
    for part, said in enumerate(words):
        go(page, part)
        hint = page.locator("#deck > section").nth(part).locator(".hold span")
        expect(hint).to_contain_text(said)
        assert hint.evaluate("(one) => one.scrollWidth <= one.clientWidth + 1"), said
