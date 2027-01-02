"""Simulations that were taken out: their addresses lead to the playground."""

import re

import pytest
from playwright.sync_api import expect
from test_page import SEEN, address, browser  # noqa: F401

GONE = "digits meaning patterns world balance bandits ants genes together arms rules".split()
OLD = ["maze.html", "attention.html", "maze.html#old", "lab.html?page=digits&alone"]
OLD += [f"lab.html?page={name}" for name in GONE] + ["playground.html?show=maze.html"]


@pytest.mark.parametrize("old", OLD)
def test_an_old_address_leads_to_the_playground(browser, address, old):  # noqa: F811
    page, problems = browser.new_page(), []
    page.add_init_script(SEEN)
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.goto(address + old, wait_until="commit")
    page.wait_for_url(re.compile(r"/playground\.html"))
    expect(page.locator("#screens > .screen:visible").first).to_be_visible(timeout=30_000)
    page.close()
    assert not problems
