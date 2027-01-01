"""What the pages of the version without a server ask first, answered beforehand."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import load_digits

from labs.digits import FILE, pictures

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "standalone"))
import opening  # noqa: E402


def test_every_page_brings_its_first_answers():
    source = (ROOT / "frontend" / "js" / "core" / "pages.js").read_text("utf-8")
    listed = set(re.findall(r'\["([a-z-]+\.html[^"]*)"', source))
    pages = opening.pages()
    assert listed | {opening.EXAMPLE} == set(pages)
    names = [opening.name_of(page) for page in pages]
    assert len(set(names)) == len(names)


@pytest.mark.parametrize("page", ["index.html", "attention.html", "lab.html?page=ties"])
def test_the_answers_can_be_read_again(tmp_path, page):
    asked = opening.pages()[page]
    opening.write(str(tmp_path), page, asked)
    kept = json.loads((tmp_path / f"{opening.name_of(page)}.json").read_text("utf-8"))
    assert [[one["path"], one["body"]] for one in kept] == asked
    for one in kept:
        content = one.get("content") or json.loads((tmp_path / one["file"]).read_text("utf-8"))
        assert content.get("state", "done") == "done"
    again = [path for one in kept for path, _body in one.get("again", [])]
    left = {"index.html": ["generate_data"], "attention.html": ["train_attention"]}
    assert again == left.get(page, [])


def test_the_digits_are_those_of_scikit_learn():
    data, (x, y) = load_digits(), pictures()
    with np.load(FILE) as kept:
        assert (kept["dots"] == data.data).all() and (kept["digit"] == data.target).all()
    order = np.random.default_rng(0).permutation(len(data.target))
    assert (x == data.data[order] / 16).all() and (y == data.target[order]).all()
