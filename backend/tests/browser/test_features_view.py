"""What the network is given of a point, chosen by a person."""

import json
from urllib.parse import unquote

import pytest
from playwright.sync_api import expect
from test_page import SEEN, address, browser  # noqa: F401


@pytest.fixture
def page(browser, address):  # noqa: F811
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    page.add_init_script(SEEN)
    problems = []
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.goto(f"{address}network.html")
    settled(page)
    yield page
    page.close()
    assert not problems


def settled(page):
    page.wait_for_function(
        "!document.body.hasAttribute('aria-busy') && document.querySelector('#scores strong')"
    )


def plan(page):
    return json.loads(unquote(page.evaluate("location.hash.slice(1)")))


def test_features_come_and_go(page):
    learned = page.locator("#about dd").nth(5)
    expect(learned).to_have_text("67")
    page.get_by_role("button", name="x₁x₂").click()
    # One more weight for each of the six neurons.
    expect(learned).to_have_text("73")
    settled(page)
    assert plan(page)["features"] == ["x1", "x2", "product"]
    page.reload()
    settled(page)
    expect(page.get_by_role("button", name="x₁x₂")).to_have_attribute("aria-pressed", "true")
    expect(learned).to_have_text("73")


def test_one_feature_always_stays(page):
    page.select_option("#example", label="The right features")
    for name in ("x₁²", "x₂²"):
        # The last one says that it cannot be taken away, and a click tells why.
        page.locator("#features").get_by_role("button", name=name).click(force=True)
    expect(page.locator("#message")).to_contain_text("at least one feature")
    expect(page.locator("#features [aria-pressed=true]")).to_have_count(1)


def test_the_pictures_calculate_what_the_backend_does(page):
    """The chance of a point on the page is the one in the picture of the answer."""
    off = page.evaluate(
        """async () => {
            const at = (name) => import(new URL(name, location.href).href);
            const { forward } = await at("js/network/signals.js");
            const { unpack } = await at("js/core/neurons.js");
            const { answersTo } = await at("js/network/fold.js");
            const features = ["x2", "x1_squared", "product", "sin_x1", "sin_x2"];
            const run = await (await fetch("train_network", {
                method: "POST", headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ features, layers: [5, 4], epochs: 40 }),
            })).json();
            const frame = run.frames.at(-1), bytes = unpack(frame.output), side = 64;
            let most = 0;
            for (let k = 0; k < side * side; k += 37) {
                const place = (n) => ((n + 0.5) / side) * 2 * run.reach - run.reach;
                const point = [place(k % side), -place(Math.floor(k / side))];
                const chance = forward(point, frame, "tanh", features).at(-1)[0];
                const all = answersTo([point], frame, "tanh", features).at(-1)[0];
                most = Math.max(most, Math.abs(chance - bytes[k] / 255), Math.abs(chance - all));
            }
            return most;
        }"""
    )
    # The weights come with four digits and the picture with 256 steps.
    assert off < 0.01
