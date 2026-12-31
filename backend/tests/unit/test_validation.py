"""The page `docs/validation.md` says how right the numbers are. This keeps it true."""

import ast
import math
import os
import re
from pathlib import Path

import numpy as np
import pytest
import validation_page as page
from reference_checks import CHECKS, EPS, NONLINEAR, ROUNDING, nist

from algorithms import ALGORITHMS
from core.expressions import FUNCTIONS
from labs import LABS
from models import MODELS
from models.activations import ACTIVATIONS
from services.agents.agent_service import RULES
from services.borders.border_steps import METHODS as BORDERS
from services.clusters.cluster_service import METHODS as GROUPS
from services.networks.optimizers import OPTIMIZERS

TEXT = page.PAGE.read_text(encoding="utf-8")
SHOWN = page.shown_errors(TEXT) if CHECKS else []


def agrees(shown: float, measured: float, kind: str) -> bool:
    """Whether the page still tells the truth. Nothing is smaller than one rounding."""
    shown, measured = max(shown, EPS), max(measured, EPS)
    return abs(math.log(shown / measured)) <= math.log(100 if kind == ROUNDING else 2.1)


@pytest.mark.parametrize("k", range(len(CHECKS)), ids=[one.method for one in CHECKS])
def test_the_error_is_below_its_limit_and_the_one_on_the_page(k):
    one, measured = CHECKS[k], CHECKS[k].measure()
    if math.isnan(measured):
        pytest.skip("SciPy came without its test data")
    assert measured <= one.tolerance
    assert agrees(float(SHOWN[k]), measured, one.kind), (
        f"the page says {SHOWN[k]}, measured is {measured:.1e}: "
        "run python -m tests.unit.validation_page"
    )


def test_the_page_is_the_one_that_would_be_written():
    assert len(SHOWN) == len(CHECKS)
    assert TEXT == page.write([float(error) for error in SHOWN])


def test_the_line_on_the_page_of_the_app_says_the_same():
    """Everything a person can choose has a line, the one that follows from the comparisons."""
    text = page.LINES.read_text(encoding="utf-8")
    assert text == page.lines()
    wanted = {f"algorithm {a.name}" for a in ALGORITHMS} | {f"optimizer {n}" for n in OPTIMIZERS}
    wanted |= {f"border {n}" for n in BORDERS} | {f"groups {n}" for n in GROUPS}
    wanted |= {f"lab {lab} {method}" for lab in LABS for method in LABS[lab].methods}
    wanted |= {f"agent {n}" for n in RULES}
    wanted |= {"page attention", "page diffusion", "page gan", "page physics"}
    assert set(page.said()) == wanted
    for place in set(re.findall(r', "([a-z-]+)"\],', text)):
        assert TEXT.count(f'<a id="{place}"></a>') == 1


def test_a_page_that_is_wrong_is_noticed():
    assert agrees(1e-15, 5e-14, ROUNDING) and not agrees(1e-15, 5e-13, ROUNDING)
    assert not agrees(2e-8, 5e-8, "method") and not agrees(1.0, 3.0, "chance")


def test_everything_has_a_place_on_the_page():
    there = {f"algorithm {a.name}" for a in ALGORITHMS}
    there |= {f"model {m.name}" for m in MODELS} | {f"agent {n}" for n in RULES}
    there |= {f"function {n}" for n in FUNCTIONS} | {f"activation {n}" for n in ACTIVATIONS}
    there |= {f"border {n}" for n in BORDERS} | {f"groups {n}" for n in GROUPS}
    there |= {f"lab {lab} {method}" for lab in LABS for method in LABS[lab].methods}
    # Most optimizers of the networks are the algorithms of the first page.
    there |= {f"optimizer {name}" for name, one in OPTIMIZERS.items() if not one.algorithm}
    there |= {"page attention", "page diffusion", "page gan", "page physics"}
    rows = (*page.ELSEWHERE, *page.INSIDE, *page.OPEN)
    named = [one.covers for one in CHECKS] + [row[-1] for row in rows]
    told = {subject for covers in named for subject in covers}
    assert there - told == set()
    assert {one for one in told - there if not one.startswith(("score", "optimizer"))} == set()


def test_the_tests_it_names_exist():
    for _what, _source, test, _covers in (*page.ELSEWHERE, *page.INSIDE):
        file, name = test.split("::")
        tree = ast.parse((Path(__file__).parent / file).read_text(encoding="utf-8"))
        assert name in {one.name for one in tree.body if isinstance(one, ast.FunctionDef)}, test


@pytest.mark.skipif("NIST_STRD" not in os.environ, reason="needs the files of NIST")
@pytest.mark.parametrize("name", NONLINEAR)
def test_certified_nonlinear_fits(name):
    found = nist(Path(os.environ["NIST_STRD"]), name)
    # 11 certified digits: half of the last one of a number that begins with 1.
    assert found["cost"] < 5e-11
    assert tuple(np.array(found["weights"]) < 1e-6) == page.NIST_FOUND[name]


def test_the_first_page_counts_the_methods_rightly():
    readme = (page.PAGE.parents[1] / "README.md").read_text(encoding="utf-8")
    lines = [text for text, _row in page.said().values()]
    inside = sum(text.startswith("Only tested inside") for text in lines)
    open_ = sum(text.startswith("Not checked") for text in lines)
    assert f"{len(lines) - inside - open_} of the {len(lines)} methods" in readme
    assert f"{inside} are only tested inside the app" in readme
    assert f"{open_} are not checked" in readme
