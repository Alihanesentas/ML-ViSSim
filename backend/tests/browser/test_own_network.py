"""Own points and own activations on the page of the whole network."""

import json
from urllib.parse import unquote

import pytest
from playwright.sync_api import expect
from test_page import address, alone, browser  # noqa: F401

SETTLED = "!document.body.hasAttribute('aria-busy') && document.querySelector('#scores strong')"


def settled(page):
    page.wait_for_timeout(150)
    page.wait_for_function(SETTLED)


@pytest.fixture
def page(browser, address):  # noqa: F811
    page = browser.new_page(viewport={"width": 1440, "height": 900}, reduced_motion="reduce")
    page.add_init_script("Storage.prototype.getItem = () => 'seen'")
    problems = []
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.goto(alone(f"{address}network.html"))
    settled(page)
    yield page
    page.close()
    assert not problems


def plan(page):
    return json.loads(unquote(page.evaluate("location.hash.slice(1)")))


def test_an_activation_is_typed_in(page):
    field = page.get_by_label("Custom activation")
    field.fill("ln(z)")
    field.press("Enter")
    expect(page.locator("#activation-problem")).to_contain_text("no value at z")
    field.fill("z * sigmoid(2 z)")
    field.press("Enter")
    expect(page.locator("#activation-problem")).to_be_empty()
    choice = page.get_by_label("Activation", exact=True)
    expect(choice).to_have_value("z * sigmoid(2 z)")
    settled(page)
    # The folded sheet and the lights calculate it as well.
    page.locator("[name=show][value=fold]").evaluate("radio => radio.click()")
    page.reload()
    settled(page)
    expect(choice).to_have_value("z * sigmoid(2 z)")


def test_the_page_calculates_it_like_the_backend(page):
    off = page.evaluate(
        """async () => {
            const at = (name) => import(new URL(`js/${name}`, location.href).href);
            const { forward, addActivation } = await at("network/signals.js");
            const { post } = await at("core/api.js"), { unpack } = await at("core/neurons.js");
            const { answersTo } = await at("network/fold.js");
            const formula = "sin(z) + z / 2", plan = { layers: [5, 4], epochs: 40 };
            addActivation(formula, await post("read_activation", { formula }));
            const run = await post("train_network", { ...plan, activation: formula });
            const frame = run.frames.at(-1), bytes = unpack(frame.output), side = 64;
            const place = (n) => ((n + 0.5) / side) * 2 * run.reach - run.reach;
            let most = 0;
            for (let k = 0; k < side * side; k += 37) {
                const point = [place(k % side), -place(Math.floor(k / side))];
                const chance = forward(point, frame, formula).at(-1)[0];
                const all = answersTo([point], frame, formula).at(-1)[0];
                const off = [Math.abs(chance - bytes[k] / 255), Math.abs(chance - all)];
                most = Math.max(most, ...off);
            }
            return most;
        }"""
    )
    assert off < 0.01


def test_points_are_drawn(page):
    page.get_by_label("Shape", exact=True).select_option("own")
    settled(page)
    # The points that were there are the beginning.
    expect(page.locator("#board-count")).to_have_text("100 blue, 100 orange")
    page.click("#board-empty")
    expect(page.locator("#board-count")).to_have_text("0 blue, 0 orange")
    board = page.locator("#board")
    board.scroll_into_view_if_needed()
    box = board.bounding_box()
    for brush, down in (("0", 0.2), ("1", 0.8)):
        page.locator(f"[name=brush][value='{brush}']").evaluate("radio => radio.click()")
        page.mouse.move(box["x"] + 20, box["y"] + down * box["height"])
        page.mouse.down()
        page.mouse.move(box["x"] + 230, box["y"] + down * box["height"], steps=40)
        page.mouse.up()
    settled(page)
    given = plan(page)["points"]
    assert min(given["y"].count(0), given["y"].count(1)) > 15
    assert all(point[1] > 0 for point, y in zip(given["x"], given["y"], strict=True) if y == 0)
    expect(page.locator("#scores")).to_contain_text("100")
    page.locator("[name=show][value=split]").evaluate("radio => radio.click()")
    expect(page.locator("#scores")).to_contain_text("held-out points")
    page.reload()
    settled(page)
    assert plan(page)["points"] == given
    # Another shape puts them away, and they come back.
    page.get_by_label("Shape", exact=True).select_option("circles")
    settled(page)
    assert "points" not in plan(page)
    expect(page.locator("#own-points")).to_be_hidden()


def test_a_table_brings_points_and_stays_private(page):
    page.get_by_label("Shape", exact=True).select_option("own")
    settled(page)
    rows = "\n".join(f"{k},{k * 7 % 31},{50 - k},{'ill' if k > 24 else 'well'}" for k in range(50))
    file = {"name": "p.csv", "mimeType": "text/csv", "buffer": f"a,b,c,state\n{rows}".encode()}
    page.set_input_files("#points-file", file)
    expect(page.locator("#points-note")).to_contain_text("Blue is ill, orange is well")
    settled(page)
    page.get_by_label("x₂").select_option("c")
    expect(page.get_by_label("x₂")).to_have_value("c")
    settled(page)
    expect(page.locator("#board-count")).to_have_text("25 blue, 25 orange")
    assert "#" not in page.url


def test_a_phone_has_room_for_all_of_it(browser, address):  # noqa: F811
    page = browser.new_page(viewport={"width": 390, "height": 844})
    page.add_init_script("Storage.prototype.getItem = () => 'seen'")
    page.goto(alone(f"{address}network.html"))
    settled(page)
    page.get_by_label("Shape", exact=True).select_option("own")
    settled(page)
    assert page.evaluate("document.documentElement.scrollWidth") == 390
    page.close()
