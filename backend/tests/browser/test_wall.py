"""Sixteen networks that differ only in what they began with."""

import json
from urllib.parse import unquote

from playwright.sync_api import expect
from test_network_page import colours, page  # noqa: F401
from test_page import address, browser  # noqa: F401


def plan(page):  # noqa: F811
    return json.loads(unquote(page.url.split("#")[1]))


def settled(page):  # noqa: F811
    page.wait_for_function("!document.body.hasAttribute('aria-busy')", timeout=60000)


def test_sixteen_networks_are_shown_and_one_can_be_chosen(page, address):  # noqa: F811
    asked = []
    page.on(
        "request",
        lambda request: (
            request.method == "POST" and asked.append(request.url.removeprefix(address))
        ),
    )
    page.locator("label", has_text="16 starts").click()
    page.wait_for_function("document.getElementById('wall').width > 400")
    settled(page)
    assert colours(page, "wall") > 100
    assert asked == ["train_many"]
    # The first one is the network of the page itself. The last one stands at the lower right.
    assert plan(page)["seed"] == 0
    place = page.evaluate(
        """async () => {
            const { networkAt } = await import(new URL("js/network/wall.js", location.href).href);
            const canvas = document.getElementById("wall"), many = { seeds: [...Array(16).keys()] };
            for (let y = canvas.clientHeight; y > 0; y -= 5)
                for (let x = canvas.clientWidth; x > 0; x -= 5)
                    if (networkAt(canvas, many, x, y) === 15) return { x, y };
        }"""
    )
    page.locator("#wall").click(position=place)
    settled(page)
    assert plan(page)["seed"] == 15
    # The other fifteen are known already.
    assert asked == ["train_many", "train_network"]


def test_the_example_opens_the_wall(page):  # noqa: F811
    page.select_option("#example", label="16 random initializations")
    expect(page.locator("#example-text")).not_to_have_text("")
    settled(page)
    expect(page.locator("#wall")).to_be_visible()
    page.wait_for_timeout(300)
    assert colours(page, "wall") > 100
    page.select_option("#example", label="Two spirals")
    settled(page)
    expect(page.locator("#wall")).to_be_hidden()
    expect(page.locator("#net")).to_be_visible()


def test_too_much_work_is_said_and_not_waited_for(page):  # noqa: F811
    page.route("**/train_many", lambda route: route.fulfill(status=400, json={"error": "Too long"}))
    page.locator("label", has_text="16 starts").click()
    expect(page.locator("#message")).to_have_text("Too long")
    settled(page)
    assert colours(page, "wall") == 1


def test_every_algorithm_trains_the_same_network(page):  # noqa: F811
    with page.expect_response("**/train_algorithms") as answer:
        page.locator("label", has_text="Optimizers").click()
    many = answer.value.json()
    settled(page)
    assert colours(page, "wall") > 100
    place = page.evaluate(
        """async (names) => {
            const { networkAt } = await import(new URL("js/network/wall.js", location.href).href);
            const canvas = document.getElementById("wall"), many = { labels: names };
            for (let y = 0; y < canvas.clientHeight; y += 5)
                for (let x = 0; x < canvas.clientWidth; x += 5)
                    if (networkAt(canvas, many, x, y) === names.indexOf("lion")) return { x, y };
        }""",
        many["algorithms"],
    )
    page.locator("#wall").click(position=place)
    settled(page)
    chosen = plan(page)
    assert (chosen["optimizer"], chosen["rate"]) == ("lion", 0.002)
    # One that needs all points at every step leaves nothing to choose there.
    expect(page.locator("[data-name=batch]")).to_have_count(1)
    page.select_option("[aria-label=Algorithm]", "rprop")
    settled(page)
    expect(page.locator("[data-name=batch]")).to_have_count(0)
