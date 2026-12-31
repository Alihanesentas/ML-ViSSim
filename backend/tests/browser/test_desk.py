"""The lab as somebody meets it: its screens, the ball on the surface, and the old addresses."""

import re

import pytest
from playwright.sync_api import expect
from test_page import SEEN, address, browser  # noqa: F401

TRAINING = 'desk.open.find(({ kind }) => kind.name === "training")?.screen.scene'
READY = f"""!document.body.hasAttribute('aria-busy') && window.desk
    && {TRAINING}?.walkers?.length && !{TRAINING}.morphing"""
# For every ball: how far it stands from the cost of its step and from the surface, and whether the
# surface is between it and the viewer. The surface is asked as it is drawn, with a ray.
BALLS = (
    """async (step) => {
    const { Raycaster, Vector3 } = await import("three"), scene = """
    + TRAINING
    + """;
    scene.setTime(step ?? scene.walkers[0].steps, true);
    scene.scene.updateMatrixWorld(true);
    scene.cameras.space.updateMatrixWorld(true);
    const eye = scene.cameras.space.position, hit = (from, way, far) =>
        new Raycaster(from, way, 0, far).intersectObject(scene.ground)[0];
    return scene.walkers.filter(({ run }) => run.color !== "--map").map((walker) => {
        const { costs } = walker, at = walker.ball.position.clone(), way = at.clone().sub(eye);
        const k = Math.min(scene.time, walker.steps);
        const top = hit(new Vector3(at.x, 5, at.z), new Vector3(0, -1, 0), 9);
        return {
            cost: costs[k], off: at.y - scene.height(costs[k]),
            above: top ? at.y - top.point.y : null,
            hidden: !!hit(eye.clone(), way.clone().normalize(), way.length() - 0.03),
        };
    });
}"""
)


@pytest.fixture
def lab(browser, address):  # noqa: F811
    context = browser.new_context(viewport={"width": 1440, "height": 900})
    context.add_init_script(SEEN)
    page, problems = context.new_page(), []
    page.on("pageerror", lambda error: problems.append(str(error)))

    def go(place="playground.html"):
        page.goto(f"{address}{place}")
        return page

    yield go
    context.close()
    assert not problems


def ready(page):
    page.wait_for_function(READY, timeout=60_000)
    page.wait_for_timeout(300)


@pytest.mark.parametrize("example", range(8))
def test_the_last_ball_lies_in_the_valley_and_in_sight(lab, example):
    page = lab()
    ready(page)
    page.select_option("#example", index=example + 1)
    page.wait_for_timeout(600)
    ready(page)
    end = page.evaluate(BALLS, None)
    print("BALL", example, end)
    lift = 0.021 * 1.12
    for ball in end:
        # The ball stands on its foot, and the foot is at the cost of the last step.
        assert ball["off"] == pytest.approx(lift, abs=1e-6)
    # The plane goes through the end of the first algorithm, so there the ball lies on the surface.
    assert end[0]["above"] == pytest.approx(lift, abs=2e-3)
    assert not end[0]["hidden"]
    for step in (0, 3, 20):
        for ball in page.evaluate(BALLS, step):
            assert ball["off"] == pytest.approx(lift, abs=1e-6)


def test_a_view_that_was_turned_by_hand_stays(lab):
    page = lab()
    ready(page)
    place = f"{TRAINING}.cameras.space.position.toArray()"
    box = page.locator("[data-screen=training] canvas").first.bounding_box()
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.down()
    page.mouse.move(box["x"] + box["width"] / 2 + 90, box["y"] + box["height"] / 2, steps=5)
    page.mouse.up()
    page.wait_for_timeout(1500)
    turned = page.evaluate(place)
    page.select_option("#example", index=2)
    page.wait_for_timeout(600)
    ready(page)
    assert page.evaluate(place) == pytest.approx(turned, abs=1e-3)


@pytest.mark.parametrize(
    ("old", "title"),
    [
        ("network.html", "A whole network"),
        ("maze.html", "Maze"),
        ("lab.html?page=chaos", "Chaos"),
    ],
)
def test_an_old_address_opens_its_page_in_the_lab(lab, old, title):
    page = lab(old)
    expect(page).to_have_url(re.compile(r"/playground\.html\?show="))
    frame = page.locator("#screens .screen.full iframe")
    expect(frame).to_have_count(1)
    assert old in frame.get_attribute("src")
    inside = frame.content_frame
    expect(inside.locator("body")).not_to_have_attribute(
        "aria-busy", re.compile(".*"), timeout=60_000
    )
    print("TITLE", page.locator("#screens .screen.full h2").inner_text())


def test_the_bare_address_is_the_lab(lab):
    page = lab("")
    expect(page).to_have_url(re.compile(r"/playground\.html(#.*)?$"))
    ready(page)
    shown = page.locator("#screens > .screen:visible")
    names = shown.evaluate_all("(all) => all.map((one) => one.dataset.screen)")
    assert sorted(names) == ["features", "maths", "training"]


def test_a_table_of_ones_own_is_shown_at_once(lab, tmp_path):
    page = lab()
    ready(page)
    file = tmp_path / "homes.csv"
    lines = [f"{40 + 7 * k % 90},{1 + k % 4},{100 + 3 * (40 + 7 * k % 90)}" for k in range(60)]
    file.write_text("size,rooms,price\n" + "\n".join(lines))
    page.set_input_files("#file", file)
    expect(page.locator("#file-note")).to_contain_text("60")
    expect(page.locator("[data-screen=table]").first).to_be_visible()
    ready(page) if page.evaluate(f"!!({TRAINING})") else None
    expect(page.locator("#message")).to_be_empty()
