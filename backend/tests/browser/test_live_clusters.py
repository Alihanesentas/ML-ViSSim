"""The clustering of the introduction is calculated in the page, step by step as in the backend."""

import json
import re
from base64 import b64decode
from math import exp, pi, sqrt

import numpy as np
import pytest
from playwright.sync_api import expect
from test_intro_page import DRAWN, PHONES, SIZES, go, looks_like, rests
from test_page import address, browser  # noqa: F401

from services.clusters.cluster_service import ClusterService, Search
from services.data.cluster_data import Cloud, Recipe, make_cloud
from tests.unit.record_slides import FOLDER, cloud

FEW = np.array([[0.1, 0.2], [0.1, 0.2], [0.9, -0.4], [-1.0, 0.7], [0.15, 0.2]])
CLOUDS = {
    "recorded": cloud(),
    "blobs": make_cloud(Recipe(rows=200, groups=5, spread=0.25, uneven=0.6, unlike=0.7, seed=3)),
    "strays": make_cloud(Recipe(rows=150, groups=3, stretch=9, strays=0.2, seed=1)),
    "few": Cloud(FEW, np.array([0, 0, 1, 1, -1]), 2.0),
}
STEPS = """async ([method, x, starts]) => {
    const live = await import("/js/intro/live/clusters.js");
    const { settled, frames } = live[method](Float64Array.from(x), starts);
    const lists = ([name, v]) => [name, ArrayBuffer.isView(v) ? [...v] : v];
    const plain = (one) => Object.fromEntries(Object.entries(one).map(lists));
    return { settled, frames: frames.map(plain) };
}"""
AGREES = """async ([made, labels]) =>
    (await import("/js/intro/live/clusters.js")).agreement(made, labels)"""


KEPT = json.loads((FOLDER / "clusters.json").read_text("utf-8"))


def flat(frames):
    return np.array([np.ravel(one["centres"]) for one in frames])


@pytest.fixture(scope="module")
def page(browser, address):  # noqa: F811
    page = browser.new_page()
    page.goto(f"{address}assets/intro/sine.json")  # a small file of the same place
    yield page
    page.close()


def backend(of, method, groups, seed):
    found = ClusterService().find(of, Search(method=method, groups=groups, seed=seed))
    return found, found["frames"], np.array(found["frames"][0]["centres"]).ravel().tolist()


@pytest.mark.parametrize(("groups", "seed"), [(1, 0), (2, 1), (4, 6), (5, 3), (8, 2)])
@pytest.mark.parametrize("name", CLOUDS)
def test_k_means_is_the_same_step_by_step(page, name, groups, seed):
    of = CLOUDS[name]
    groups = min(groups, len(of.x))
    found, frames, starts = backend(of, "means", groups, seed)
    labels = np.frombuffer(b64decode(found["labels"]), "u1").reshape(len(frames), -1)
    live = page.evaluate(STEPS, ["means", of.x.ravel().tolist(), starts])
    assert live["settled"] == found["settled"]
    assert [one["did"] for one in live["frames"]] == [one["did"] for one in frames]
    for mine, theirs, own in zip(live["frames"], frames, labels, strict=True):
        assert mine["centres"] == pytest.approx(np.ravel(theirs["centres"]).tolist(), abs=1e-12)
        assert mine["labels"] == own.tolist() and mine["changed"] == theirs["changed"]
        assert mine["score"] == pytest.approx(theirs["score"], rel=1e-11, abs=1e-12)
    same = page.evaluate(AGREES, [of.made.tolist(), live["frames"][-1]["labels"]])
    assert same == pytest.approx(frames[-1]["agreement"], abs=1e-12)


@pytest.mark.parametrize(("groups", "seed"), [(1, 0), (2, 1), (4, 6), (6, 3), (8, 2)])
@pytest.mark.parametrize("name", CLOUDS)
def test_the_mixture_is_the_same_step_by_step(page, name, groups, seed):
    of = CLOUDS[name]
    groups = min(groups, len(of.x))
    found, frames, starts = backend(of, "mixture", groups, seed)
    parts = np.frombuffer(b64decode(found["parts"]), "<f4").reshape(len(frames), -1, groups)
    live = page.evaluate(STEPS, ["mixture", of.x.ravel().tolist(), starts])
    assert live["settled"] == found["settled"] and len(live["frames"]) == len(frames)
    for mine, theirs, part in zip(live["frames"], frames, parts, strict=True):
        for what in ("centres", "shares"):
            assert mine[what] == pytest.approx(np.ravel(theirs[what]).tolist(), abs=1e-8)
        spreads = np.array(theirs["spreads"])
        flat = np.stack([spreads[:, 0, 0], spreads[:, 0, 1], spreads[:, 1, 1]], axis=1)
        assert mine["spreads"] == pytest.approx(flat.ravel().tolist(), abs=1e-8)
        assert mine["score"] == pytest.approx(theirs["score"], abs=1e-9)
        sure = np.sort(part, axis=1)[:, -1] - np.sort(part, axis=1)[:, -2:].min(axis=1) > 1e-5
        if groups > 1:
            assert (np.array(mine["labels"]) == part.argmax(axis=1))[sure].all()


@pytest.mark.parametrize(
    ("near", "enough"), [(0.01, 5), (0.05, 3), (0.13, 5), (0.13, 12), (0.25, 5), (0.6, 2), (3, 1)]
)
@pytest.mark.parametrize("name", CLOUDS)
def test_dbscan_is_the_same_in_every_event(page, name, near, enough):
    of = CLOUDS[name]
    found = ClusterService().find(of, Search(method="density", near=near, enough=enough))
    live = page.evaluate(
        """async ([x, near, enough, made]) => {
            const live = await import("/js/intro/live/clusters.js");
            const { labels, counts, ...found } = live.density(Float64Array.from(x), near, enough);
            return { ...found, counts: [...counts], agreement: live.agreement(made, labels) };
        }""",
        [of.x.ravel().tolist(), near, enough, of.made.tolist()],
    )
    assert live["events"] == [list(one) for one in found["events"]]
    assert live["counts"] == found["counts"] and live["groups"] == found["groups"]
    assert live["agreement"] == pytest.approx(found["agreements"][-1], abs=1e-12)


def test_the_first_state_is_the_recorded_run(page):
    means, mixture, density = page.evaluate(
        """async () => {
            const live = await import("/js/intro/live/clusters.js");
            const all = await (await fetch("/assets/intro/clusters.json")).json();
            const { density } = all;
            const x = Float64Array.from(all.points.flat()), starts = all.starts.flat().slice(0, 8);
            const plain = ({ frames }) => frames.map(({ centres }) => [...centres]);
            const { events } = live.density(x, density.near, density.enough);
            return [plain(live.means(x, starts)), plain(live.mixture(x, starts)),
                events.map(([point, , group]) => [point, group])];
        }"""
    )
    assert np.array(means) == pytest.approx(flat(KEPT["means"]), abs=6e-4)
    assert np.array(mixture) == pytest.approx(flat(KEPT["mixture"]), abs=6e-5)
    assert density == KEPT["density"]["events"]


# ---- The slide

PART = 3
# The first slide is then a map, which does not need a graphics chip to be there soon.
NO_WEBGL = """const before = HTMLCanvasElement.prototype.getContext;
HTMLCanvasElement.prototype.getContext = function (kind, ...rest) {
    return kind.startsWith("webgl") ? null : before.call(this, kind, ...rest);
};"""


@pytest.fixture
def slide(browser, address):  # noqa: F811
    pages = []

    def at(size="desk"):
        touch = size in PHONES
        page = browser.new_context(
            viewport=dict(zip(("width", "height"), SIZES[size], strict=True)),
            is_mobile=touch,
            has_touch=touch,
            reduced_motion="reduce",
        ).new_page()
        page.set_default_timeout(60_000)
        page.problems = []
        page.on("pageerror", lambda error: page.problems.append(str(error)))
        page.add_init_script(NO_WEBGL)
        page.goto(f"{address}intro.html")
        page.wait_for_function("document.body.dataset.ready === ''")
        pages.append(page)
        go(page, PART)
        return page

    yield at
    for page in pages:
        assert not page.problems
        page.context.close()


def told(page, text):
    expect(page.locator("#told")).to_have_text(re.compile(text))


def choose(page, method):
    page.locator(f"input[value={method}] + span").click()


def change(page, name, value):
    field = page.locator(f"[data-show=clusters] [data-name={name}] [type=number]")
    field.fill(str(value))
    field.press("Tab")


def places(page):
    """Where a pair of numbers is on the screen, from what the picture says under the pointer."""
    box = page.locator(".picture").nth(PART).bounding_box()
    seen = []
    for share in (0.3, 0.7):
        x, y = box["x"] + box["width"] * share, box["y"] + box["height"] * share
        page.mouse.move(x, y)
        said = page.locator(".picture").nth(PART).locator(".place").inner_text()
        a, b = (float(v) for v in re.findall(r"-?\d+\.?\d*", said.replace("−", "-"))[-2:])
        seen.append(((x, y), (a, b)))
    ((x0, y0), (a0, b0)), ((x1, y1), (a1, b1)) = seen
    return lambda a, b: (
        x0 + (a - a0) * (x1 - x0) / (a1 - a0),
        y0 + (b - b0) * (y1 - y0) / (b1 - b0),
    )


def drag(page, start, end):
    page.mouse.move(*start)
    page.mouse.down()
    page.mouse.move(*end, steps=6)
    page.mouse.up()


def test_the_radius_decides_how_many_groups_there_are(slide):
    page = slide()
    told(page, "^4 groups found, 2 points left out")
    for near, text in ((0.25, "^3 groups found"), (0.65, "^One group"), (0.01, "^Nothing is")):
        change(page, "near", near)
        told(page, text)
    change(page, "near", 0.13)
    change(page, "enough", 20)
    told(page, "289 points left out")
    page.keyboard.press("Escape")
    page.locator("#play").focus()
    for text in ("^4 groups found, 2", "^Nothing is", "^One group"):
        page.keyboard.press("Control+z")
        told(page, text)


def test_a_click_adds_a_point_and_its_numbers_are_shown(slide):
    page = slide()
    at, lines = places(page), page.locator("[data-show=clusters] .sum .line")
    page.mouse.click(*at(0.6, 0.6))
    told(page, "3 points left out")
    expect(lines.first).to_contain_text("itself included")
    expect(lines.first.locator("b")).to_have_text("1")
    expect(lines.nth(2).locator("b")).to_have_text("noise")
    # Dragged into an arc, it belongs to the group of this arc.
    drag(page, at(0.6, 0.6), at(-0.5, 0.72))
    told(page, "^4 groups found, 2 points left out")
    expect(lines.nth(2).locator("b")).to_have_text("core")
    page.keyboard.press("Control+z")
    told(page, "3 points left out")
    page.keyboard.press("Control+z")
    told(page, "2 points left out")


@pytest.mark.parametrize("method", ["means", "mixture"])
def test_a_dragged_centre_begins_there_as_in_the_backend(slide, method):
    page = slide()
    choose(page, method)
    told(page, "^Settled")
    at, centres = places(page), [list(one) for one in KEPT[method][-1]["centres"]]
    goal = [-0.9, -1.25]
    drag(page, at(*centres[0]), at(*goal))
    centres[0] = goal
    search = Search(method=method, start="own", centres=tuple(map(tuple, centres)))
    frames = ClusterService().find(CLOUDS["recorded"], search)["frames"]
    score = f"{frames[-1]['score']:.4g}".replace("-", "−")
    told(page, f"^Settled after {len(frames) - 1} steps: .* {re.escape(score)}")
    # The step before the last one, and the first one
    page.locator("#less").click()
    told(page, f"^Step {len(frames) - 2}")
    page.locator("#more").click()
    page.keyboard.press("Control+z")
    told(page, f"^Settled after {len(KEPT[method]) - 1} steps")


@pytest.mark.parametrize("method", ["means", "mixture", "density"])
def test_the_numbers_of_the_calculation_give_their_value(slide, method):
    page = slide()
    choose(page, method)
    checked, lines = 0, page.locator("[data-show=clusters] .sum .line")
    for _ in range(4):
        for line in lines.all():
            shown, value = line.locator("small").inner_text(), line.locator("b").inner_text()
            text = shown.replace("−", "-").replace("²", "**2").replace("·", "*")
            text = re.sub(
                r"√([\d.]+)", r"sqrt(\1)", text.replace("2π", "2*pi").replace("√(", "sqrt(")
            )
            words = set(re.findall(r"[^\W\d]+", text))
            if not words <= {"sqrt", "exp", "pi"} or re.search(r"[×,≥<]", text + value):
                continue
            result = eval(text, {"sqrt": sqrt, "exp": exp, "pi": pi})
            assert float(value.replace("−", "-")) == pytest.approx(result, rel=0.006), shown
            checked += 1
        page.locator("#less").click()
    assert checked >= 8


def test_a_line_of_the_calculation_lights_up_what_it_is_about(slide):
    page = slide()
    for method in ("means", "mixture", "density"):
        choose(page, method)
        page.mouse.move(5, 300)
        before, seen = page.evaluate(DRAWN, PART), set()
        for line in page.locator("[data-show=clusters] .sum .line").all():
            line.hover()
            seen.add(page.evaluate(DRAWN, PART))
        assert before not in seen and len(seen) >= 4
        page.mouse.move(5, 300)
        looks_like(page, PART, before)


def test_a_finger_adds_a_point_and_the_slide_stays(slide):
    page = slide("phone")
    box = page.locator(".picture").nth(PART).bounding_box()
    # Left of the arcs there is room.
    page.touchscreen.tap(box["x"] + box["width"] * 0.2, box["y"] + box["height"] * 0.35)
    told(page, "3 points left out")
    rests(page, PART)
