"""The guide: its links lead to examples that are there, and what it says has to be true."""

import re
from html.parser import HTMLParser

import pytest

from app import WEB_CLIENT
from labs import LABS

FOLDERS = {"index": "surface", "compare-surfaces": "compare"}


class Reader(HTMLParser):
    """The parts of the guide with their links to examples, all other links, and all explained words."""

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


@pytest.fixture(scope="module")
def guide():
    reader = Reader()
    reader.feed((WEB_CLIENT / "guide.html").read_text("utf-8"))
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
