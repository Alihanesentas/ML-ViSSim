# Work of others

The [MIT license](LICENSE) covers the code and texts of ML-ViSSim. These parts belong to others and
keep their own terms.

## In this repository

| Files | From | Terms |
|---|---|---|
| `frontend/vendor/` | [three.js](https://threejs.org) | MIT, see [`LICENSE-three`](frontend/vendor/LICENSE-three) |
| `frontend/vendor/instrument-sans.woff2` | [Instrument Sans](https://github.com/Instrument/instrument-sans) | SIL Open Font License 1.1, see [`LICENSE-instrument-sans`](frontend/vendor/LICENSE-instrument-sans) |
| `backend/services/data/digits.npz` | [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49) by E. Alpaydin and C. Kaynak (UCI), the 1797 test digits | CC BY 4.0. Only the file format is another one |
| `exp` and `tanh` in `standalone/python/loops.c` | the numbers of the formulas in the [Cephes](https://www.netlib.org/cephes/) library by Stephen L. Moshier | free to use, as its author says |

## Loaded, but not in this repository

`start.py` and `standalone/build.py` fetch the packages named in the `requirements.txt` files.

| Package | Terms |
|---|---|
| NumPy, SciPy, scikit-learn, joblib, threadpoolctl | BSD 3-Clause |
| Flask, Werkzeug, Jinja2, MarkupSafe, click, ItsDangerous | BSD 3-Clause |
| Blinker | MIT |
| [Pyodide](https://pyodide.org) (Python for the browser, only in the version without a server) | MPL 2.0; Python itself: PSF License |

The version without a server carries Flask and the plain Python packages below it in `backend.zip`,
each with its licence. The browser loads Pyodide, NumPy, SciPy and scikit-learn unchanged from the
jsDelivr network.
