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
    pages = {page.name for page in WEB_CLIENT.glob("*.html")} - {"lab.html", "simulations.html"}
    assert {href for href, _ in LINES} == pages | {"playground.html?goal=solve"} | {
        f"lab.html?page={name}" for name in LABS
    }
    assert {f"{picture}.webp" for _, picture in LINES} == {
        file.name for file in (WEB_CLIENT / "assets" / "gallery").iterdir()
    }
    for file in (WEB_CLIENT / "assets" / "gallery").iterdir():
        assert file.stat().st_size < 90_000


def test_the_numbers_on_the_page_are_right():
    assert len(LINES) == 39 and PAGE.count("39 ") >= 2
    assert len(RECIPES) == len(list(ALGORITHMS)) - 1 == 36 and "Each of the 36 algorithms" in PAGE
    assert len(TORCH) == 12 and "twelve algorithms" in PAGE


def test_the_line_of_adam_is_a_real_one():
    adam = ALGORITHMS.get("Adam")({"learning_rate": 0.1})
    model, data = ModelService().get("himmelblau"), DataService().generate("curve")
    line = worked_steps(model, adam, data, np.array([-1.0, 2.0]), 2, 1)[0][1]

    def said(part):
        return re.search(f'id="sample-{part}">([^<]+)<', PAGE)[1]

    assert said("formula") == f"{line['name']} = {line['formula']}"
    assert said("numbers") == line["numbers"][0]
    assert said("value") == "= " + line["value"].strip("()").split(", ")[0]
