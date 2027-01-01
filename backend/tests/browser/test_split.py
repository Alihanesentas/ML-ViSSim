"""Train, validation and test, and what their scores are worth."""

import json
import re
from urllib.parse import unquote

import pytest
from playwright.sync_api import expect
from test_network_page import colours, fact, page  # noqa: F401
from test_page import address, alone, browser, stop  # noqa: F401


def plan(page):  # noqa: F811
    return json.loads(unquote(page.url.split("#")[1]))


def settled(page):  # noqa: F811
    page.wait_for_function("!document.body.hasAttribute('aria-busy')", timeout=60000)


def last_epoch(page):  # noqa: F811
    stop(page)
    page.evaluate(
        "const t = document.querySelector('#time'); t.step = 1; t.value = t.max;"
        "t.dispatchEvent(new Event('input'))"
    )


def shares(page):  # noqa: F811
    return [
        float(re.match(r"[\d.]+", text)[0])
        for text in page.locator("#scores strong").all_inner_texts()
    ]


@pytest.fixture
def split(page):  # noqa: F811
    page.asked = []
    # What is calculated. The equations below the results also fetch a few files.
    page.on(
        "request",
        lambda request: request.method == "POST" and page.asked.append(request.url.split("/")[-1]),
    )
    page.locator("#view label:has([value=split][name=show])").click()
    settled(page)
    last_epoch(page)
    return page


def answer(page, address, **more):  # noqa: F811
    asked = plan(page) | {"vary": "split"} | more
    return page.request.post(f"{address}train_splits", data=asked).json()


def test_the_three_scores_are_those_of_the_backend(split, address):  # noqa: F811
    assert split.asked == ["train_splits"]
    assert colours(split, "parts") > 100
    right = answer(split, address)["right"]
    names = ("train", "validation", "test", "world")
    assert shares(split) == pytest.approx([100 * right[n][-1][0] for n in names], abs=0.051)
    expect(split.locator("#scores")).to_contain_text("Validation, 40 points")
    expect(split.locator("#panel-loss .keys")).to_have_text("TrainValidationTest2,000 new points")
    split.locator("#best").click()
    epoch = re.search(r"Epoch (\d+)", split.locator("#now").inner_text())[1]
    assert fact(split, "Early stopping at") == f"epoch {epoch}"
    # The other views speak of the network that learned from all points again.
    split.locator("#view label", has_text="Neurons").click()
    expect(split.locator("#scores div")).to_have_count(2)
    expect(split.locator("#parts")).to_be_hidden()


def test_the_next_split_is_known_already(split, address):  # noqa: F811
    split.locator("#next").click()
    settled(split)
    assert plan(split)["split_seed"] == 1
    last_epoch(split)
    right = answer(split, address)["right"]
    assert shares(split)[2] == pytest.approx(100 * right["test"][-1][1], abs=0.051)
    assert split.asked.count("train_splits") == 1 and "train_network" not in split.asked


def test_a_dot_chooses_its_split(split, address):  # noqa: F811
    place = split.evaluate(
        """async (found) => {
            const file = new URL("js/network/split.js", location.href).href;
            const { Split, open } = await import(file);
            const canvas = document.getElementById("parts"), same = new Split(canvas, () => {});
            Object.assign(same, { split: open(found), k: found.epochs.length - 1 });
            for (let y = canvas.clientHeight; y > 0; y -= 2)
                for (let x = 0; x < canvas.clientWidth; x += 2)
                    if (same.seedAt(x, y) === 9) return { x, y };
        }""",
        answer(split, address),
    )
    split.locator("#parts").click(position=place)
    settled(split)
    assert plan(split)["split_seed"] == 9


def test_another_share_makes_another_split(split):
    share = split.get_by_label("Validation, in %", exact=True)
    share.fill("10")
    share.press("Enter")
    expect(split.locator("#scores")).to_contain_text("Validation, 20 points", timeout=30000)
    settled(split)
    assert "train_network" not in split.asked and plan(split)["validation"] == 10


def test_the_example_of_the_score(page, address):  # noqa: F811
    page.select_option("#example", label="Variance of a small test set")
    settled(page)
    expect(page.locator("#say")).to_contain_text("from 58 % to 100 %", timeout=30000)
    expect(page.locator("#say")).to_contain_text("With 12 test points, one point is 8.3 %")
    found = answer(page, address)
    world = [found["right"]["world"][k][i] for i, k in enumerate(found["best"])]
    assert 0.815 < min(world) and max(world) < 0.895


def test_the_example_of_the_choice(page, address):  # noqa: F811
    page.select_option("#example", label="Selection bias")
    settled(page)
    say = page.locator("#say")
    expect(say).to_contain_text("selects initialization 14 with 95 %", timeout=30000)
    expect(say).to_contain_text("the test accuracy is 85 %, and on 2,000 new points it is 87 %")
    page.locator("#next").click()
    settled(page)
    # Another start is another network, and the sixteen are known already.
    assert plan(page)["seed"] == 15 and plan(page)["split_seed"] == 1


def test_it_fits_a_phone(browser, address):  # noqa: F811
    context = browser.new_context(viewport={"width": 360, "height": 640}, has_touch=True)
    page = context.new_page()  # noqa: F811
    page.goto(alone(f"{address}network.html"))
    page.get_by_role("button", name="Close this note").tap()
    settled(page)
    page.locator("#view label:has([value=split][name=show])").tap()
    settled(page)
    room = page.evaluate(
        """() => { const { width, height } = document.getElementById("parts");
        return [width, height, document.documentElement.scrollWidth]; }"""
    )
    assert room[2] == 360 and room[0] > 300
    assert colours(page, "parts") > 100
    context.close()
