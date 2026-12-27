"""The recipes as text, read from their own files."""

import ast
import re
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent


@lru_cache(maxsize=8)
def pieces(module: str) -> dict[str, str]:
    """The text of every function and constant of a file here, by name."""
    text = (HERE / f"{module}.py").read_text("utf-8")
    found = {}
    for node in ast.parse(text).body:
        if isinstance(node, ast.FunctionDef):
            found[node.name] = ast.get_source_segment(text, node)
        elif isinstance(node, ast.Assign):
            found[node.targets[0].id] = ast.get_source_segment(text, node)
    return found


def with_helpers(module: str, name: str) -> str:
    """A function with everything of the same file it uses, and that first."""
    known, wanted = pieces(module), []

    def add(one: str) -> None:
        for word in dict.fromkeys(re.findall(r"\w+", known[one])):
            if word in known and word != one and word not in wanted:
                add(word)
        wanted.append(one)

    add(name)
    return "\n\n\n".join(known[one] for one in wanted)
