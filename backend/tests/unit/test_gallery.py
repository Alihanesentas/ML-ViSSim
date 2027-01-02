"""The page with all simulations in pictures: what it says has to be true."""

import re

import numpy as np

from algorithms import ALGORITHMS
from app import WEB_CLIENT
from labs import LABS
from recipes import RECIPES
from recipes.notebook import TORCH
from recipes.worked import worked_steps
from services import DataService
from services.surfaces.model_service import ModelService

PAGE = (WEB_CLIENT / "simulations.html").read_text("utf-8")
LINES = re.findall(
    r'^    \["([^"]+)", "[^"]+", "([^"]+)", "[^"]+"\],$',
    (WEB_CLIENT / "js" / "core" / "pages.js").read_text(),
    re.M,
)


def test_every_page_is_in_the_list_and_has_a_picture():
    pages = {page.name for page in WEB_CLIENT.glob("*.html")} - {
        "lab.html",
        "simulations.html",
        "guide.html",
        "intro.html",
        "gradient-descent.html",
        # These two only lead to the playground.
        "maze.html",
        "attention.html",
    }
    assert {href for href, _ in LINES} == pages | {"playground.html?goal=solve"} | {
        f"lab.html?page={name}" for name in LABS
    }
    # Once for the dark look, and once for the light one.
    assert {f"{picture}{look}.webp" for _, picture in LINES for look in ("", "-light")} == {
        file.name for file in (WEB_CLIENT / "assets" / "gallery").iterdir()
    }
    for file in (WEB_CLIENT / "assets" / "gallery").iterdir():
        assert file.stat().st_size < 90_000


def test_every_screen_of_the_lab_has_a_picture_in_the_library():
    sources = [file.read_text("utf-8") for file in (WEB_CLIENT / "js" / "screens").glob("*.js")]
    names = {name for text in sources for name in re.findall(r'^  name: "([a-z]+)"', text, re.M)}
    found = {file.name for file in (WEB_CLIENT / "assets" / "lab").iterdir()}
    assert {f"{name}{look}.webp" for name in names for look in ("", "-light")} == found


def test_the_docs_list_every_page_in_its_category():
    docs = (WEB_CLIENT.parent / "docs" / "pages.md").read_text("utf-8").split("\n## ")[1]
    code = (WEB_CLIENT / "js" / "core" / "pages.js").read_text("utf-8")
    site, there = "https://alihanesentas.github.io/ML-ViSSim/", {}
    for part in docs.split("\n### ")[1:]:
        found = re.findall(r"^- \[(.+?)\]\((\S+)\): (.+)$", part, re.M)
        there[part.split("\n")[0]] = [
            [link.removeprefix(site) or "index.html", name, text] for name, link, text in found
        ]
    groups = re.findall(r'^  "([^"]+)": \[\n(.*?)^  \],$', code, re.M | re.S)
    line = r'^    \["([^"]+)", "([^"]+)", "[^"]+", "([^"]+)"\],$'
    assert there == {
        name: [list(one) for one in re.findall(line, pages, re.M)] for name, pages in groups
    }


def test_no_page_says_how_many_simulations_there_are():
    # A number reads like a limit, and more of them will come.
    top = WEB_CLIENT.parent
    for file in [*WEB_CLIENT.glob("*.html"), top / "README.md", top / "docs" / "pages.md"]:
        text = file.read_text("utf-8")
        assert not re.search(r"\b\d+ (\w+ ){0,3}(simulations|pages)\b", text), file.name


def test_the_numbers_on_the_page_are_right():
    assert len(RECIPES) == len(list(ALGORITHMS)) - 1 == 36 and "Each of the 36 algorithms" in PAGE
    assert len(TORCH) == 12 and "twelve algorithms" in PAGE


def test_every_step_of_the_way_leads_to_an_example_that_is_there():
    way = (WEB_CLIENT / "js" / "core" / "way.js").read_text("utf-8")
    steps = re.findall(r'^  \["([^"]+)", "([^"]+)", "[^"]+", "[^"]+"\],$', way, re.M)
    assert len(steps) == 8 and "Eight concepts" in PAGE
    folders = {"index": "surface"}
    for href, example in steps:
        assert href in {line[0] for line in LINES}
        if href.startswith("lab.html"):
            assert example in [one.label for one in LABS[href.split("=")[1]].examples]
        else:
            name = href.split(".")[0]
            folder = WEB_CLIENT / "js" / folders.get(name, name)
            assert any(f'"{example}"' in file.read_text("utf-8") for file in folder.glob("*.js"))
    pages = (WEB_CLIENT / "js" / "core" / "pages.js").read_text("utf-8")
    groups = re.findall(r'^  "([^"]+)": \[$', pages, re.M)
    hints = dict(re.findall(r'"([^"]+)": (\d+),', way))
    assert set(hints) <= set(groups) and all(1 <= int(step) <= 8 for step in hints.values())


def test_the_line_of_adam_is_a_real_one():
    adam = ALGORITHMS.get("Adam")({"learning_rate": 0.1})
    model, data = ModelService().get("himmelblau"), DataService().generate("curve")
    line = worked_steps(model, adam, data, np.array([-1.0, 2.0]), 2, 1)[0][1]

    def said(part):
        return re.search(f'id="sample-{part}">([^<]+)<', PAGE)[1]

    assert said("formula") == f"{line['name']} = {line['formula']}"
    assert said("numbers") == line["numbers"][0]
    assert said("value") == "= " + line["value"].strip("()").split(", ")[0]


def test_the_version_on_the_page_is_the_newest_one():
    """The workflow of a release compares it with the tag once more."""
    changes = (WEB_CLIENT.parent / "CHANGELOG.md").read_text("utf-8")
    first, *_ = re.findall(r"^## (.+)$", changes, re.M)
    last = re.search(r"^## ([\d.]+)$", changes, re.M)[1]
    here = re.search(r"<span>Version ([\d.]+)</span>", PAGE)[1]
    if first == last:
        assert here == last
    else:
        assert first == "Not released yet"
        assert [int(n) for n in here.split(".")] > [int(n) for n in last.split(".")]


def test_everything_that_others_collected_is_named():
    notices = (WEB_CLIENT.parent / "THIRD_PARTY_NOTICES.md").read_text("utf-8")
    assert all(name in notices for name in ("Alpaydin", "CC BY 4.0", "Hewitt"))
