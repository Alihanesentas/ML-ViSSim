# Work of others

The [MIT license](LICENSE) covers the code and texts of ML-ViSSim. These parts belong to others and
keep their own terms.

## In this repository

| Files | From | Terms |
|---|---|---|
| `WebFrontend/vendor/` | [three.js](https://threejs.org) | MIT, see [`LICENSE-three`](WebFrontend/vendor/LICENSE-three) |
| `UnityFrontend/Assets/TextMesh Pro/` | Unity Technologies | [Unity Companion License](https://unity.com/legal/licenses/unity-companion-license) |
| `UnityFrontend/Assets/TextMesh Pro/Fonts/LiberationSans.ttf` and the font assets made from it | Google, Red Hat | SIL Open Font License 1.1, in the same folder |
| `UnityFrontend/Assets/TextMesh Pro/Sprites/EmojiOne.*` | EmojiOne | see the attribution in the same folder |
| `UnityFrontend/Assets/TutorialInfo/`, `Readme.asset`, `Settings/`, `InputSystem_Actions.inputactions` | the project template of Unity Technologies | Unity Companion License |
| The four pictures (`.png`, `.jpeg`, `.avif`, `.jpg`) directly in `UnityFrontend/Assets/` | stock pictures from the internet | not covered by the MIT license; their terms are not known |

## Loaded, but not in this repository

`start.py` and `BrowserBackend/build.py` fetch the packages named in the `requirements.txt` files.

| Package | Terms |
|---|---|
| NumPy, SciPy, scikit-learn, joblib, threadpoolctl | BSD 3-Clause |
| Flask, Werkzeug, Jinja2, MarkupSafe, click, ItsDangerous | BSD 3-Clause |
| Blinker | MIT |
| [Pyodide](https://pyodide.org) (Python for the browser, only in the version without a server) | MPL 2.0; Python itself: PSF License |

The version without a server carries Flask and the plain Python packages below it in `backend.zip`,
each with its licence. The browser loads Pyodide, NumPy, SciPy and scikit-learn unchanged from the
jsDelivr network.
