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
    path = chart.locator(".frame").get_attribute("d")
    left, top, right, bottom = map(
        float, re.match(r"M([\d.]+) ([\d.]+)H([\d.]+)V([\d.]+)", path).groups()
    )
    starts = re.findall(r"M([\d.]+) ([\d.]+)([hv])(-?\d)", path)
    assert starts
    for x, y, way, length in starts:
        if way == "v":
            assert float(y) == (bottom if int(length) < 0 else top)
        else:
            assert float(x) == (right if int(length) < 0 else left)
