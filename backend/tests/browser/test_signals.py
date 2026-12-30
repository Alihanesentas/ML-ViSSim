"""The lights that show one point on its way through the network."""

import json
from urllib.parse import unquote

import pytest
from playwright.sync_api import expect
from test_network_page import colours, page, trained  # noqa: F401
from test_page import SEEN, address, browser  # noqa: F401


@pytest.mark.parametrize("activation", ["tanh", "sigmoid", "relu", "softplus", "sine"])
def test_the_lights_are_the_numbers_of_the_network(page, address, activation):  # noqa: F811
    """The page calculates the way of a point itself. The backend has drawn the same answers."""
    plan = json.loads(unquote(page.url.split("#")[1]))
    plan |= {"activation": activation, "layers": [5, 4, 3], "epochs": 60}
    frame = page.request.post(f"{address}train_network", data=plan).json()["frames"][-1]
    off = page.evaluate(
        """async ([frame, activation, reach]) => {
            const { forward } = await import(new URL("js/network/signals.js", location.href).href);
            const { unpack } = await import(new URL("js/core/neurons.js", location.href).href);
            const output = unpack(frame.output), side = Math.sqrt(output.length);
            const place = (k) => ((k + 0.5) / side) * 2 * reach - reach;
            let most = 0;
            for (let k = 0; k < output.length; k += 37) {
                const point = [place(k % side), -place(Math.floor(k / side))];
                const [chance] = forward(point, frame, activation).at(-1);
                most = Math.max(most, Math.abs(chance - output[k] / 255));
            }
            return most;
        }""",
        [frame, activation, 1.8],
    )
    # The picture holds 256 steps, and the weights are rounded to four digits.
    assert off < 0.01


def test_the_lights_can_be_switched_on_and_off(page):  # noqa: F811
    # Nothing moves before somebody wants it to.
    expect(page.locator("#lights")).not_to_be_checked()
    assert colours(page, "signals") == 1
    page.locator("label:has(#lights)").click()
    page.wait_for_timeout(900)
    assert colours(page, "signals") > 20
    page.locator("label:has(#lights)").click()
    expect(page.locator("#lights")).not_to_be_checked()
    page.wait_for_timeout(100)
    assert colours(page, "signals") == 1
    page.locator("label", has_text="Loss surface").click()
    expect(page.locator("label:has(#lights)")).to_be_hidden()


def test_a_chosen_point_is_sent(page):  # noqa: F811
    box = page.locator("#answer").bounding_box()
    page.wait_for_timeout(600)
    page.mouse.click(box["x"] + box["width"] * 0.3, box["y"] + box["height"] * 0.4)
    # Two layers and the answer: after that, the page says what the network makes of the point.
    page.wait_for_timeout(1900)
    assert colours(page, "signals") > 20
    # It went alone, so afterwards all is still.
    page.wait_for_timeout(4000)
    assert colours(page, "signals") == 1
