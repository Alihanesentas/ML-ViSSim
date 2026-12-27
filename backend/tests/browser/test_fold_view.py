"""The sheet that is folded layer by layer."""

import json
from urllib.parse import unquote

import pytest
from playwright.sync_api import expect
from test_network_page import page, trained  # noqa: F401
from test_page import SEEN, address, browser  # noqa: F401


@pytest.mark.parametrize("layers", [[6, 5, 4], [1], [2, 3]])
def test_the_sheet_holds_what_the_layers_answer(page, address, layers):  # noqa: F811
    """What lies above the plane is what the network calls orange, and the stages are the layers."""
    plan = json.loads(unquote(page.url.split("#")[1])) | {"layers": layers, "epochs": 60}
    run = page.request.post(f"{address}train_network", data=plan).json()
    run |= {"activation": "tanh", "sizes": [2, *layers, 1]}
    found = page.evaluate(
        """async (run) => {
            const at = (name) => import(new URL(`js/network/${name}`, location.href).href);
            const { answersTo, stagesOf } = await at("fold.js");
            const { forward } = await at("signals.js");
            const points = run.points.x, frame = run.frames.at(-1), early = run.frames[9];
            const all = answersTo(points, frame, "tanh");
            let most = 0;
            points.forEach((point, p) => forward(point, frame, "tanh").forEach((layer, l) =>
                layer.forEach((answer, i) => {
                    most = Math.max(most, Math.abs(answer - all[l][p * layer.length + i]));
                })));
            const wrong = [frame, early].map((frame) => {
                const { stages, cut, chance } = stagesOf(points, points.length, frame, run);
                const last = stages.at(-1);
                return [...chance].filter((c, p) =>
                    Math.abs(c - 0.5) > 0.01 && c > 0.5 !== last[3 * p + 1] > cut).length;
            });
            const stages = stagesOf(points, points.length, frame, run).stages.length;
            return { most, wrong, stages };
        }""",
        run,
    )
    assert found["most"] < 1e-12
    assert found["wrong"] == [0, 0]
    assert found["stages"] == len(layers) + 1


def picture(page):  # noqa: F811
    return page.locator("#folds").screenshot()


def test_the_sheet_folds_by_itself_and_on_request(page):  # noqa: F811
    page.locator("label", has_text="Folding").click()
    note, stages = page.locator("#fold-note"), page.locator("#stages")
    expect(note).to_contain_text("One flat cut is left", timeout=10000)
    expect(stages.get_by_role("button")).to_have_text(["Fold", "Data", "Layer 1", "Layer 2"])
    expect(stages.locator("[aria-pressed=true]")).to_have_text("Layer 2")
    page.wait_for_timeout(4500)
    folded = picture(page)
    stages.get_by_role("button", name="Data").click()
    expect(note).to_contain_text("The plane of the data")
    page.wait_for_timeout(4500)
    flat = picture(page)
    assert flat != folded
    # Back to the first epoch: the sheet follows the training.
    stages.get_by_role("button", name="Layer 2").click()
    page.wait_for_timeout(4500)
    last = picture(page)
    page.locator("#reset").click()
    page.wait_for_timeout(500)
    assert picture(page) != last


def test_the_other_views_come_back(page):  # noqa: F811
    for name, shown, hidden in (
        ("Folding", "#folds", "#net"),
        ("Loss surface", "#surface", "#folds"),
        ("Neurons", "#net", "#folds"),
    ):
        page.locator("label", has_text=name).click()
        expect(page.locator(shown)).to_be_visible()
        expect(page.locator(hidden)).to_be_hidden()
    expect(page.locator("#fold-note")).to_be_hidden()
    expect(page.locator("#stages")).to_be_hidden()


def test_without_movement_the_last_layer_is_there_at_once(browser, address):  # noqa: F811
    page = browser.new_page(reduced_motion="reduce")  # noqa: F811
    page.add_init_script(SEEN)
    page.goto(f"{address}network.html")
    trained(page)
    page.locator("label", has_text="Folding").click()
    page.wait_for_timeout(1500)
    first = picture(page)
    page.wait_for_timeout(900)
    same = picture(page) == first
    assert same
    page.close()
