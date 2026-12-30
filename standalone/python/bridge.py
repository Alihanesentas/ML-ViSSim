"""Hands the requests of the page to the backend, inside the visitor's browser."""

import traceback

from loops import use_quick_loops

from app import create_app

if not use_quick_loops():
    print("NumPy keeps its own loops, which are slower")

app = create_app()
# Otherwise Flask would turn a missing package into an error page before we see it.
app.config["PROPAGATE_EXCEPTIONS"] = True
client = app.test_client()


def answer(path: str, method: str, body: str | None) -> tuple[int, str]:
    """Status and content. Status 0 means that the package named in the content is missing."""
    try:
        given = client.open(f"/{path}", method=method, data=body, content_type="application/json")
    except ModuleNotFoundError as missing:
        return 0, missing.name or ""
    except Exception:
        traceback.print_exc()
        return 500, "{}"
    return given.status_code, given.get_data(as_text=True)
