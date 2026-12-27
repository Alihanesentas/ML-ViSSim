"""Runs a part of the browser tests, so that several computers can share them: PART=2/4."""

import os


def pytest_collection_modifyitems(config, items):
    part = os.environ.get("PART")
    if not part:
        return
    mine, parts = map(int, part.split("/"))
    if not 1 <= mine <= parts:
        raise ValueError(f"PART={part} is no part")
    # Every test belongs to exactly one part. Taking turns shares out the long files evenly.
    items[:], others = (
        [item for i, item in enumerate(items) if (i % parts == mine - 1) == wanted]
        for wanted in (True, False)
    )
    config.hook.pytest_deselected(items=others)
