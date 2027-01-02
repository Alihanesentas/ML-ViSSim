"""The charts as figures: their axes, and saving them as a table or as a picture."""

import csv
import re
import xml.etree.ElementTree as ET

import pytest
from playwright.sync_api import expect
from test_page import SEEN, address, alone, browser  # noqa: F401


@pytest.fixture
def chart(browser, address):  # noqa: F811
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    page.add_init_script(SEEN)
    problems = []
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.goto(alone(f"{address}clusters.html"))
    chart = page.locator("#progress")
    expect(chart.locator(".frame")).to_be_visible(timeout=60_000)
    chart.hover(position={"x": 300, "y": 70})
    yield chart
    page.close()
    assert not problems


def saved(chart, word, path):
    with chart.page.expect_download() as download:
        chart.locator(".tools a", has_text=word).last.click()
    download.value.save_as(path)
    return download.value.suggested_filename


def test_the_numbers_are_saved_in_full(chart, tmp_path):
    name = saved(chart, "CSV", tmp_path / "chart.csv")
    assert re.fullmatch(r"ml-vissim-[a-z0-9-]+\.csv", name)
    head, *rows = csv.reader((tmp_path / "chart.csv").read_text().splitlines())
    assert head[:2] == ["series", "Step"] and head[2].startswith("Inertia")
    last = int(chart.page.locator("#time").get_attribute("max"))
    assert [int(step) for _, step, _ in rows] == list(range(last + 1))
    values = [float(value) for *_, value in rows]
    assert values == sorted(values, reverse=True), "k-means never makes the inertia larger"


def test_the_picture_stands_alone(chart, tmp_path):
    saved(chart, "SVG", tmp_path / "chart.svg")
    picture = ET.parse(tmp_path / "chart.svg").getroot()
    assert picture.tag.endswith("svg") and float(picture.get("width")) > 300
    text = ET.tostring(picture, encoding="unicode")
    assert "var(--" not in text and "CSV" not in text
    assert "Inertia" in text


def test_the_tools_are_reached_with_the_keyboard(chart):
    tool = chart.locator(".tools a").first
    chart.page.mouse.move(5, 5)
    tool.focus()
    expect(chart.locator(".tools")).to_have_css("opacity", "1")
    with chart.page.expect_download():
        tool.press("Enter")


def test_the_ticks_point_inwards_on_all_sides(chart):
    read = "(e, names) => names.map((name) => Number(e.getAttribute(name)))"
    frame = chart.locator(".frame rect").evaluate(read, ["x", "y", "width", "height"])
    left, top, right, bottom = frame[0], frame[1], frame[0] + frame[2], frame[1] + frame[3]
    ends = ["x1", "y1", "x2", "y2"]
    ticks = [tick.evaluate(read, ends) for tick in chart.locator(".frame line").all()]
    sides = {"left": 0, "right": 0, "top": 0, "bottom": 0}
    for x1, y1, x2, y2 in ticks:
        sides["left"] += x1 == left and x2 > x1
        sides["right"] += x1 == right and x2 < x1
        sides["top"] += y1 == top and y2 > y1
        sides["bottom"] += y1 == bottom and y2 < y1
    assert sum(sides.values()) == len(ticks)
    assert sides["left"] == sides["right"] > 1 and sides["top"] == sides["bottom"] > 1


@pytest.mark.parametrize("name", ["clusters.html", "lab.html?page=curves"])
def test_a_flat_picture_tells_the_place_under_the_pointer(browser, address, name):  # noqa: F811
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    page.add_init_script(SEEN)
    page.goto(alone(address + name))
    page.wait_for_function("!document.querySelector('#stage').inert")
    told = page.locator("output.place")
    expect(told).to_be_hidden()
    box = page.locator("#plane").bounding_box()
    places = []
    for x in (200, 300, 400):
        page.mouse.move(box["x"] + x, box["y"] + 200)
        expect(told).to_be_visible()
        numbers = re.findall(r"−?\d+\.\d+", told.inner_text())
        places.append([float(number.replace("−", "-")) for number in numbers])
    (a, y), (b, _), (c, _) = places
    assert a < b < c and b - a == pytest.approx(c - b, abs=0.03)
    assert all(other == y for _, other in places)
    page.mouse.move(box["x"] + 3, box["y"] + 200)
    expect(told).to_be_hidden()
    page.close()


# What is drawn by hand in the lab: where the frame is, as the picture itself says it.
def test_the_screens_of_the_lab_tell_the_place_under_the_pointer(browser, address):  # noqa: F811
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    page.add_init_script(SEEN)
    page.goto(f"{address}playground.html?example=2")
    ready = "!document.body.hasAttribute('aria-busy') && window.desk?.board.model"
    page.wait_for_function(ready, timeout=60_000)
    page.evaluate("desk.layout = { row: ['predictions', 'data', 'basins'] }")
    for name, names in (("predictions", ["true y", "predicted"]), ("data", ["PC 1", "PC 2"])):
        screen = page.locator(f"[data-screen={name}]")
        told = screen.locator("output.place")
        box = screen.locator("canvas").bounding_box()
        page.wait_for_timeout(800)
        places = []
        for part in (0.4, 0.5, 0.6):
            page.mouse.move(box["x"] + part * box["width"], box["y"] + box["height"] / 2)
            expect(told).to_be_visible()
            assert all(one in told.inner_text() for one in names)
            numbers = re.findall(r"−?\d+\.?\d*$", told.locator("span").first.inner_text())
            places.append(float(numbers[0].replace("−", "-")))
        assert places[0] < places[1] < places[2]
        page.mouse.move(box["x"] + 2, box["y"] + box["height"] / 2)
        expect(told).to_be_hidden()
    page.close()
