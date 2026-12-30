"""Whatever can be set has words that say what it is: the files in frontend/help."""

import json
from pathlib import Path

import pytest

from algorithms import ALGORITHMS
from core import hyperparameters
from labs import LABS
from labs.lab import Choice, Dial
from models import MODELS

HELP = Path(__file__).parents[3] / "frontend" / "help"
FILES = sorted(str(path.relative_to(HELP))[:-5] for path in HELP.rglob("*.json"))
LONGEST = 300  # letters. More than that is not read beside a slider


def words(name):
    """A file with those it uses, as the page reads it."""
    own = json.loads((HELP / f"{name}.json").read_text(encoding="utf-8"))
    used = {}
    for other in own.pop("use", []):
        used |= words(other)
    return used | own


def about(said, owner, name):
    found = said.get(f"{owner}.{name}", said.get(name, said.get(f"{owner}.*")))
    return {"text": found} if isinstance(found, str) else found


def texts(entry):
    if isinstance(entry, str):
        return [entry]
    return [
        *([entry["text"]] if "text" in entry else []),
        *entry.get("options", {}).values(),
        *entry.get("also", {}).values(),
    ]


@pytest.mark.parametrize("name", FILES)
def test_the_words_are_short_and_whole_sentences(name):
    for key, entry in words(name).items():
        assert texts(entry), key
        for text in texts(entry):
            assert text == text.strip() and text.endswith((".", "?")), (key, text)
            assert len(text) <= LONGEST and "—" not in text, (key, len(text))


@pytest.mark.parametrize("lab", LABS)
def test_every_setting_of_a_lab_is_explained(lab):
    said, used = words(f"labs/{lab}"), set()
    own = json.loads((HELP / "labs" / f"{lab}.json").read_text(encoding="utf-8"))
    for method, one in LABS[lab].methods.items():
        for setting in (*LABS[lab].settings, *one.settings):
            found = about(said, method, setting.name)
            assert found, f"{method}: {setting.name} ({setting.label}) has no words"
            special = f"{method}.{setting.name}"
            used.add(special if special in said else setting.name)
            if isinstance(setting, Choice):
                options = found.get("options", {})
                # Files that several labs share may hold more than one of them has.
                assert setting.name not in own or not set(options) - set(setting.options), options
                left = set(setting.options) - set(options)
                assert found.get("plain") or not left, f"{setting.name}: {left} have no words"
            else:
                assert isinstance(setting, Dial) and "options" not in found, setting.name
    # Words for something that is gone are wrong words.
    assert set(own) - used <= {"use"}


def test_there_is_a_file_for_every_lab_and_no_other():
    assert {path.stem for path in (HELP / "labs").glob("*.json")} == set(LABS)


@pytest.mark.parametrize(("file", "table"), [("algorithms", ALGORITHMS), ("models", MODELS)])
def test_every_setting_of_the_algorithms_and_models_is_explained(file, table):
    said, used = words(file), {"schedule", "span"}
    for one in table:
        for setting in one.hyperparameters:
            found = about(said, one.name, setting.name)
            assert found, f"{one.name}: {setting.name} ({setting.label}) has no words"
            special = f"{one.name}.{setting.name}"
            used |= {special if special in said else setting.name, f"{one.name}.*"}
            if isinstance(setting, hyperparameters.Choice):
                left = {key for key, _ in setting.options} - set(found.get("options", {}))
                assert not left, f"{one.name}: {left} of {setting.name} have no words"
    # Settings that somebody makes up in a rule of their own have no other words.
    assert set(said) - used <= {"OwnRule.*"}
