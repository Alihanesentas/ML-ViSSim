"""What a shared link shows. Nothing tells us when it is broken, so it is tested."""

import re
from pathlib import Path

import pytest

WEB_CLIENT = Path(__file__).resolve().parents[2] / "WebFrontend"
SITE = "https://alihanesentas.github.io/ML-ViSSim/"
PAGES = sorted(page.name for page in WEB_CLIENT.glob("*.html"))


@pytest.mark.parametrize("name", PAGES)
def test_a_shared_link_shows_a_picture_and_a_description(name):
    page = (WEB_CLIENT / name).read_text("utf-8")
    said = dict(re.findall(r'<meta (?:property|name)="([^"]+)" content="([^"]+)">', page))
    assert said["og:title"] == re.search("<title>(.+)</title>", page)[1]
    assert 40 < len(said["description"]) <= 160
    assert said["og:description"] == said["description"]
    assert said["og:url"] == SITE + ("" if name == "index.html" else name)
    assert said["twitter:card"] == "summary_large_image"
    # The address has to be a whole one, and the file has to be there.
    assert said["og:image"].startswith(SITE)
    picture = (WEB_CLIENT / said["og:image"].removeprefix(SITE)).read_bytes()
    assert picture.startswith(b"\x89PNG")
    width, height = (int.from_bytes(picture[at : at + 4], "big") for at in (16, 20))
    assert (width, height) == (1200, 630)
    # WhatsApp leaves out larger pictures.
    assert len(picture) < 300_000
