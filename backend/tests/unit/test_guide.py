"""The guide: its links lead to examples that are there, and what it says has to be true."""

import re
from html.parser import HTMLParser

import pytest

from algorithms import ALGORITHMS
from app import WEB_CLIENT
from labs import LABS
from services import DataService
from services.surfaces.analysis_service import analyze
from services.surfaces.catalog import describe_model
from services.surfaces.model_service import ModelService
from services.surfaces.starts_service import try_starts

FOLDERS = {"index": "surface", "compare-surfaces": "compare"}


class Reader(HTMLParser):
    """The parts of the guide with their links to examples, all other links and explained words."""

    def __init__(self):
        super().__init__()
        self.ids, self.parts, self.words, self.inside = [], {}, [], []
        self.part, self.link, self.word, self.open = None, None, None, False

    def handle_starttag(self, tag, attributes):
        given = dict(attributes)
        if "id" in given:
            self.ids.append(given["id"])
        if tag == "section":
            self.part = given["id"]
            self.parts[self.part] = {"examples": [], "headings": 0}
        elif tag == "h3":
            self.parts[self.part]["headings"] += 1
        elif tag == "ul":
            self.open = given.get("class") == "open"
        elif tag == "a":
            if given["href"].startswith("#"):
                self.inside.append(given["href"][1:])
            self.link = [given["href"], ""] if self.open else None
        elif tag == "dfn":
            self.word = ""

    def handle_endtag(self, tag):
        if tag == "ul":
            self.open = False
        elif tag == "a" and self.link:
            self.parts[self.part]["examples"].append(tuple(self.link))
            self.link = None
        elif tag == "dfn":
            self.words.append(self.word)
            self.word = None

    def handle_data(self, data):
        if self.link:
            self.link[1] += data
        if self.word is not None:
            self.word += data


GUIDE = (WEB_CLIENT / "guide.html").read_text("utf-8")


@pytest.fixture(scope="module")
def guide():
    reader = Reader()
    reader.feed(GUIDE)
    return reader


def test_every_example_the_guide_names_is_there(guide):
    for name, part in guide.parts.items():
        assert part["headings"] == 1 and part["examples"], name
        for href, example in part["examples"]:
            if href.startswith("lab.html?page="):
                assert example in [one.label for one in LABS[href.split("=")[1]].examples], example
                continue
            page = href.split(".html")[0]
            folder = WEB_CLIENT / "js" / FOLDERS.get(page, page)
            files = [file.read_text("utf-8") for file in folder.glob("*.js")]
            assert any(f'"{example}"' in file for file in files), example


def test_every_simulation_is_in_the_guide(guide):
    pages = (WEB_CLIENT / "js" / "core" / "pages.js").read_text("utf-8")
    all_of_them = set(re.findall(r'^    \["([^"]+)", "[^"]+", "[^"]+", "[^"]+"\],$', pages, re.M))
    explained = {href for part in guide.parts.values() for href, _ in part["examples"]}
    assert explained == all_of_them


def test_links_inside_the_guide_lead_somewhere_and_words_are_explained_once(guide):
    assert len(guide.ids) == len(set(guide.ids))
    assert set(guide.inside) <= set(guide.ids)
    words = [word.lower() for word in guide.words]
    assert len(words) == len(set(words)) and all(words)


def test_the_ten_steps_come_in_the_order_of_the_guide(guide):
    way = (WEB_CLIENT / "js" / "core" / "way.js").read_text("utf-8")
    steps = re.findall(r'^  \["([^"]+)", "([^"]+)", "[^"]+", "[^"]+"\],$', way, re.M)
    parts = [[tuple(one) for one in part["examples"]] for part in guide.parts.values()]
    places = [next(k for k, examples in enumerate(parts) if step in examples) for step in steps]
    assert len(places) == 10 and places == sorted(places)


def test_the_numbers_of_the_first_chapter_are_right():
    models, data = ModelService(), DataService()
    valley = analyze(models.get("curve_regression"), data.generate("curve", 200, 0.3, 0, 1))
    assert round(valley["condition_number"]) == 55 and "55 times" in GUIDE
    assert 7 < valley["condition_number"] ** 0.5 < 7.6 and "about seven times" in GUIDE
    ground, line = models.get("styblinski_tang"), data.generate("line", 200, 0.3, 0, 1)
    settings = {"learning_rate": 0.02}
    for name, more, arrive in [("GradientDescent", {}, 36), ("Momentum", {"momentum": 0.9}, 49)]:
        algorithm = ALGORITHMS.get(name)(settings | more)
        assert round(try_starts(ground, algorithm, line, 300, 12)["arrived"] * 144) == arrive
        assert re.search(rf"from {arrive}\b", GUIDE)
    race = set(describe_model(models.get("himmelblau"))["algorithms"]) - {"OwnRule"}
    assert len(race) == 34 and "lets 34 algorithms" in GUIDE


def test_the_kinds_of_evolution_are_counted_without_pure_chance():
    assert len(set(LABS["offspring"].methods) - {"chance"}) == 15
    assert "The fifteen kinds of evolution" in GUIDE
