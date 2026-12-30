"""Makes the version of ML-ViSSim that needs no server: `python standalone/build.py site`

The folder it writes can be put on any host for plain files, such as GitHub Pages. The page and the
backend are the same as with a server. Only the way between them is another one, and what every page
shows first is calculated here. That needs the packages of the backend, `backend/requirements.txt`.
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import opening

HERE = Path(__file__).resolve().parent
BACKEND = HERE.parent / "backend"
WEB_CLIENT = HERE.parent / "frontend"
NOT_NEEDED = {"tests"}


def backend_files():
    """Every module of the backend, and its tables, with their places in the archive."""
    for file in sorted([*BACKEND.rglob("*.py"), *BACKEND.rglob("*.npz")]):
        place = file.relative_to(BACKEND)
        if place.parts[0] not in NOT_NEEDED and not place.parts[0].startswith("."):
            yield file, place
    for name in ("bridge.py", "loops.py", "loops.wasm"):
        yield HERE / "python" / name, Path(name)


def package_files(folder: str):
    """The plain Python packages with their licences."""
    wanted = ["--requirement", HERE / "requirements.txt", "--target", folder]
    only = ["--no-deps", "--only-binary", ":all:", "--platform", "any", "--no-compile"]
    pip = [sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check"]
    subprocess.run([*pip, *wanted, *only], check=True)
    for file in sorted(Path(folder).rglob("*")):
        place = file.relative_to(folder)
        if file.is_file() and place.parts[0] != "bin":
            yield file, place


def build(site: Path) -> None:
    if site.exists():
        raise SystemExit(f"{site} exists already")
    shutil.copytree(WEB_CLIENT, site)
    # These take the place of the files with the same names.
    shutil.copytree(HERE / "web", site, dirs_exist_ok=True)
    with (
        tempfile.TemporaryDirectory() as folder,
        ZipFile(site / "backend.zip", "w", ZIP_DEFLATED) as archive,
    ):
        for file, place in [*package_files(folder), *backend_files()]:
            archive.write(file, place.as_posix())
    opening.write_all(site / "first")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Name the folder for the site: python standalone/build.py site")
    build(Path(sys.argv[1]))
