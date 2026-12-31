import re

import pytest

from app import WEB_CLIENT


def test_the_page_and_all_its_files_are_served(client):
    names = set()
    for path in ("/", *(page.name for page in WEB_CLIENT.glob("*.html"))):
        with client.get(path) as page:
            assert page.status_code == 200
            found = re.findall(r'(?:src|href)="([^"]+)"', page.text)
            names |= {name for name in found if not name.startswith("https:")}
    for script in (WEB_CLIENT / "js").rglob("*.js"):
        for name in re.findall(r'(?:from|import) ?\(?"(\.[^"]+)"', script.read_text()):
            names.add((script.parent / name).resolve().relative_to(WEB_CLIENT).as_posix())
    assert {"js/surface/main.js", "js/core/api.js", "vendor/OrbitControls.js"} <= names
    for name in names | {"vendor/three.module.min.js", "vendor/three.core.min.js"}:
        with client.get(f"/{name}") as answer:
            assert answer.status_code == 200, name


@pytest.mark.parametrize("path", ["/../backend/app.py", "/%2e%2e/backend/app.py"])
def test_nothing_else_is_served(client, path):
    assert client.get(path).status_code == 404


def test_the_page_loads_nothing_from_the_internet():
    for file in [
        *WEB_CLIENT.glob("*.html"),
        *(WEB_CLIENT / "js").rglob("*.js"),
        *(WEB_CLIENT / "css").glob("*.css"),
    ]:
        # These lines only tell other sites where to find the page and its picture.
        text = re.sub(r'<meta property="og:(url|image)" content="[^"]+">', "", file.read_text())
        # And these are links, which open only when somebody clicks them.
        text = re.sub(r'<a href="https://github.com/Alihanesentas/ML-ViSSim[^"]*">', "", text)
        if file.name == "checked.js":
            page = "https://github.com/Alihanesentas/ML-ViSSim/blob/main/docs/validation.md"
            text = text.replace(f'const PAGE = "{page}";', "")
        found = re.findall(r"https?://[^\s\"')]+", text)
        assert set(found) <= {"http://www.w3.org/2000/svg"}, file.name
