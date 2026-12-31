"""The page on which a whole network is trained."""

import json
from urllib.parse import unquote

import pytest
from playwright.sync_api import expect
from test_page import SEEN, address, alone, browser, stop  # noqa: F401


@pytest.fixture
def page(browser, address):  # noqa: F811
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    page.add_init_script(SEEN)
    problems = []
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.goto(alone(f"{address}network.html"))
    trained(page)
    yield page
    page.close()
    assert not problems


def trained(page):
    """Waits for the numbers, stops the playback and goes to the last epoch."""
    page.wait_for_function(
        "!document.body.hasAttribute('aria-busy') && document.querySelector('#scores strong')"
    )
    stop(page)
    page.evaluate(
        "const t = document.querySelector('#time'); t.step = 1; t.value = t.max;"
        "t.dispatchEvent(new Event('input'))"
    )


def fact(page, name):
    return page.locator(f"#about dt:text-is('{name}') + dd").inner_text()


def colours(page, canvas):
    return page.evaluate(
        """(id) => { const c = document.getElementById(id);
        const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
        const seen = new Set();
        for (let k = 0; k < d.length; k += 4) seen.add(d[k] << 16 | d[k + 1] << 8 | d[k + 2]);
        return seen.size; }""",
        canvas,
    )


def test_the_page_shows_the_numbers_of_the_training(page, address):  # noqa: F811
    plan = json.loads(unquote(page.url.split("#")[1]))
    result = page.request.post(f"{address}train_network", data=plan).json()
    assert float(fact(page, "Training loss")) == pytest.approx(
        result["history"]["loss_seen"][-1], rel=1e-5
    )
    expect(page.locator("#now")).to_have_text("Epoch 200 of 200")
    assert colours(page, "net") > 100 and colours(page, "answer") > 100
    page.locator("#best").click()
    expect(page.locator("#now")).to_have_text(f"Epoch {result['history']['best_epoch']} of 200")


def test_layers_can_be_added_and_removed(page):
    before = int(fact(page, "Parameters"))
    page.get_by_role("button", name="Add a layer").click()
    page.wait_for_function(f"!document.querySelector('#about').innerText.includes('{before}\\n')")
    trained(page)
    assert int(fact(page, "Parameters")) == before + 6 * 6 + 6
    page.reload()
    trained(page)
    expect(page.locator(".layer")).to_have_count(3)
    page.get_by_role("button", name="Remove layer 3").click()
    expect(page.locator(".layer")).to_have_count(2)


@pytest.mark.parametrize(
    ("example", "says"),
    [
        ("Two spirals", "Converged"),
        ("Overfitting", "Overfitting since"),
        ("Vanishing gradients", "Hardly better than chance"),
        ("XOR needs hidden neurons", ""),
        ("Learning rate too high", ""),
    ],
)
def test_the_examples_show_what_they_say(page, example, says):
    before = page.url
    page.get_by_label("Examples").select_option(label=example)
    page.wait_for_function("(old) => location.href !== old", arg=before)
    trained(page)
    expect(page.locator("#say")).to_contain_text(says)
    page.get_by_role("tab", name="Gradient per layer").click()
    assert page.locator("#slopes path").count() >= page.locator(".layer").count() + 1
    page.locator("label", has_text="Loss surface").click()
    expect(page.locator("#labels")).to_contain_text("main direction")
    expect(page.locator("#message")).to_be_empty()


def test_the_two_pages_link_to_each_other(page):
    page.locator(".pages > details > summary").click()
    page.locator(".pages details summary", has_text="Optimization").click()
    page.get_by_role("link", name="Optimizers on a cost surface").click()
    title = page.locator("#screens .full h2")
    expect(title).to_have_text("Optimizers on a cost surface", timeout=30_000)
    page.goto(alone(f"{page.url.split('playground.html')[0]}index.html"))
    page.wait_for_selector("#numbers .run")
    page.locator(".pages > details > summary").click()
    page.locator(".pages details summary", has_text="Neural networks").click()
    page.get_by_role("link", name="Neural network (MLP)").click()
    expect(title).to_have_text("Neural network (MLP)", timeout=30_000)


def test_small_screens_do_not_scroll_sideways(browser, address):  # noqa: F811
    page = browser.new_page(viewport={"width": 390, "height": 800})
    page.add_init_script(SEEN)
    page.goto(alone(f"{address}network.html"))
    trained(page)
    assert page.evaluate("document.documentElement.scrollWidth") <= 390
    assert page.locator("#net").bounding_box()["height"] > 250
    page.close()
