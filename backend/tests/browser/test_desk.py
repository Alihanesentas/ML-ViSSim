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


def chosen(page, example):
    """Opens an example, counted from 0, and waits for it. The first one is there already."""
    if example:
        with page.expect_response("**/run_playground", timeout=60_000):
            page.select_option("#example", str(example))
    ready(page)
    page.wait_for_function(f"!{TRAINING}.morphing")
    page.wait_for_timeout(300)


@pytest.mark.parametrize("example", range(9))
def test_the_last_ball_lies_in_the_valley_and_in_sight(lab, example):
    page = lab()
    ready(page)
    chosen(page, example)
    end = page.evaluate(BALLS, None)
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
    box = page.locator("[data-screen=training] canvas").first.bounding_box()
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.down()
    page.mouse.move(box["x"] + box["width"] / 2 + 90, box["y"] + box["height"] / 2, steps=5)
    page.mouse.up()
    # What an example brings is another surface. It is drawn from where the person has turned it to.
    page.evaluate(f"Object.assign({TRAINING}, {{ face: () => {{ window.faced = true; }} }})")
    chosen(page, 2)
    assert page.evaluate("window.faced") is None


@pytest.mark.parametrize(
    ("old", "title"),
    [
        ("network.html", "Neural network (MLP)"),
        ("lab.html?page=curves", "Regression and uncertainty"),
        ("lab.html?page=law", "Equation discovery (SINDy)"),
    ],
)
def test_an_old_address_opens_its_page_in_the_lab(lab, old, title):
    page = lab(old)
    expect(page).to_have_url(re.compile(r"/playground\.html"))
    frame = page.locator("#screens .screen.full iframe")
    expect(frame).to_have_count(1)
    assert old in frame.get_attribute("src")
    inside = frame.content_frame
    expect(inside.locator("body")).not_to_have_attribute(
        "aria-busy", re.compile(".*"), timeout=60_000
    )
    expect(page.locator("#screens .screen.full h2")).to_have_text(title)


@pytest.mark.parametrize("old", ["maze.html", "lab.html?page=chaos", "index.html"])
def test_a_page_without_use_for_a_table_stays_a_page(lab, old):
    page = lab(old)
    expect(page.locator("#time")).to_be_visible()
    assert old in page.url
    page = lab(f"playground.html?show={old.replace('?', '%3F').replace('=', '%3D')}")
    page.wait_for_url(re.compile(re.escape(old)))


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
    page.wait_for_function("!document.body.hasAttribute('aria-busy')")
    expect(page.locator("#message")).to_be_empty()


def test_every_control_of_the_lab_says_what_it_does(lab):
    page = lab()
    ready(page)
    page.click("#plus")
    for tab in page.locator("#shelf [role=tab]").all():
        tab.click()
        missing = page.evaluate("import('/js/core/help.js').then((help) => help.missing())")
        assert missing == []


def test_the_tour_of_the_lab_shows_every_part(lab):
    page = lab()
    ready(page)
    page.click("#tour")
    card = page.get_by_role("dialog")
    for step in range(1, 8):
        expect(card).to_contain_text(f"{step} of 7")
        page.wait_for_timeout(400)
        ring = page.locator("#ring").bounding_box()
        assert ring["width"] > 20 and ring["height"] > 20
        assert ring["x"] < 1440 and ring["y"] < 900
        card.get_by_role("button", name="Done" if step == 7 else "Next").click()
    expect(card).to_have_count(0)


def test_a_function_without_data_brings_its_surface_and_its_value(lab):
    page = lab()
    ready(page)
    # The Rosenbrock function has no rows. Nothing of the model before it may stay on the desk.
    chosen(page, 7)
    math = page.locator("[data-screen=maths]").inner_text()
    assert "Function value, step" in math and "Prediction" not in math
    assert page.evaluate("desk.board.table") is None
    assert page.evaluate("desk.board.model.weights.toSorted().join()") == "a,b,c,d"
    chosen(page, 2)
    assert "Prediction" in page.locator("[data-screen=maths]").inner_text()
    expect(page.locator("[data-screen=features] svg").first).to_be_visible()


def test_the_sign_of_the_training_says_where_the_ball_stands(lab):
    page = lab()
    ready(page)
    title = page.locator("[data-screen=training] h2")
    title.hover()
    title.locator(".info").hover()
    expect(page.locator("#info")).to_contain_text("at the cost of its own step")


def test_the_formula_says_where_it_is_seen_beside_a_simulation(lab):
    page = lab()
    ready(page)
    bearer = page.locator("#bearer")
    expect(bearer).to_be_hidden()
    page.evaluate("desk.add('curves')")
    # The simulation draws the model beside its own line: js/core/mine.js.
    expect(bearer).to_have_text("Shown in Features, Math, Training, Regression and uncertainty")
    expect(page.locator("#small-formula")).to_be_visible()
    page.evaluate("desk.close(desk.open.find(({ kind }) => kind.name === 'curves'))")
    expect(bearer).to_be_hidden()


def test_the_shelf_is_ordered_by_what_somebody_wants_to_do(lab):
    page = lab()
    ready(page)
    page.locator("#plus").click()
    shelf = page.locator("#shelf")
    names = shelf.locator("summary").all_text_contents()
    assert names[:4] == ["New data", "Model", "Validation", "Data"]
    assert {"Regression", "Clustering", "Time series"} < set(names)
    assert not any("imulation" in name or re.search(r"\d", name) for name in names)
    shelf.locator("summary", has_text="Clustering").click()
    group = shelf.locator("details", has=page.locator("summary", has_text="Clustering"))
    words = group.locator(".good").all_text_contents()
    assert words == ["Clusters", "Clustering", "Hierarchical and spectral clustering"]
    everything = page.evaluate(
        """async () => (await import("/js/screens/index.js")).SCREENS.length"""
    )
    assert (
        page.evaluate(
            "[...document.querySelectorAll('#shelf .good')].filter((one) => one.kind).length"
        )
        == everything
    )


def test_every_screen_can_be_dragged_in_and_says_what_it_lacks(lab):
    """A screen that the data do not fit opens all the same, and nobody's data change unasked."""
    page = lab()
    ready(page)
    page.locator("#plus").click()
    shelf = page.locator("#shelf")
    assert not shelf.locator(".good:disabled").count()
    shelf.get_by_role("searchbox").fill("decision")
    tile = shelf.locator(".good:visible", has_text="Decision boundaries")
    expect(tile.locator("small")).to_have_text("needs two classes")
    start = tile.bounding_box()
    goal = page.locator("[data-screen=features] .body").bounding_box()
    page.mouse.move(start["x"] + 30, start["y"] + 20)
    page.mouse.down()
    page.mouse.move(goal["x"] + goal["width"] / 2, goal["y"] + goal["height"] / 2, steps=8)
    page.mouse.up()
    screen = page.locator("[data-screen=borders]")
    lack = screen.locator(".lack")
    expect(lack).to_contain_text("Needs a target y of 0 and 1")
    expect(screen.locator("iframe")).to_have_count(0)
    names = "Object.keys(desk.board.table.columns).length"
    layout = "desk.open.map(({ kind }) => kind.name).sort().join()"
    opened = page.evaluate(layout)
    assert page.evaluate(names) == 10
    with page.expect_response("**/run_playground", timeout=60_000):
        lack.get_by_role("button").click()
    expect(lack).to_be_hidden(timeout=60_000)
    expect(screen.locator("iframe")).to_be_visible()
    ready(page)
    # The screens stay where they are, and what was there before is one click away.
    assert (page.evaluate(names), page.evaluate(layout)) == (2, opened)
    page.get_by_role("button", name="Undo:").click()
    expect(lack).to_be_visible(timeout=60_000)
    assert (page.evaluate(names), page.evaluate(layout)) == (10, opened)


def test_every_screen_offers_an_example_that_fits_it(lab):
    page = lab()
    ready(page)
    chosen(page, 1)
    offered = page.evaluate("""async () => {
        const { SCREENS } = await import("/js/screens/index.js");
        const { EXAMPLES } = await import("/js/playground/examples.js");
        const examples = EXAMPLES.map(([name]) => name);
        return SCREENS.map((one) => [one.name, desk.lacks(one)?.example])
            .filter(([, name]) => name).map(([one, name]) => [one, examples.indexOf(name)]);
    }""")
    assert {"borders", "dimensions", "equation"} <= {name for name, _ in offered}
    for example in {at for _, at in offered}:
        # One that was there before comes back without a new calculation.
        page.select_option("#example", str(example))
        page.wait_for_timeout(500)
        page.wait_for_function("!document.body.hasAttribute('aria-busy')", timeout=60_000)
        page.wait_for_timeout(500)
        still = """async (name) => desk.lacks((await import("/js/screens/index.js"))
            .SCREENS.find((one) => one.name === name))"""
        for name in [name for name, at in offered if at == example]:
            assert page.evaluate(still, name) is None


def test_a_network_that_solved_an_equation_wrongly_is_seen(lab):
    """Up to t = 5 this network stays at zero, which is below all heights of the solution."""
    page = lab()
    ready(page)
    page.select_option("#example", label="Logistic growth")
    page.wait_for_function("desk.board.model.used.join() === 't'", timeout=60_000)
    end = page.locator("#spans input").nth(2)
    with page.expect_response("**/run_playground", timeout=60_000):
        end.fill("5")
        end.press("Enter")
    page.wait_for_function("desk.board.table.spans.t[1] > 4", timeout=60_000)
    page.wait_for_timeout(500)
    # The line of the network is white, and this part of the picture holds nothing else as bright.
    bright = page.evaluate(
        """() => {
            const canvas = document.querySelector("[data-screen=features] canvas");
            const wide = canvas.width, high = canvas.height;
            const [x, y, w, h] = [0.7 * wide, 0.75 * high, 0.25 * wide, 0.2 * high].map(Math.round);
            const { data } = canvas.getContext("2d").getImageData(x, y, w, h);
            let count = 0;
            for (let at = 0; at < data.length; at += 4) count += data[at] > 220;
            return count / w;
        }"""
    )
    assert bright > 0.8
