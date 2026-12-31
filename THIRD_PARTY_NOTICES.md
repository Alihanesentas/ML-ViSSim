# Work of others

The [MIT license](LICENSE) covers the code and texts of ML-ViSSim. These parts belong to others and
keep their own terms.

## In this repository

| Files | From | Terms |
|---|---|---|
| `frontend/vendor/` | [three.js](https://threejs.org) | MIT, see [`LICENSE-three`](frontend/vendor/LICENSE-three) |
| `frontend/vendor/barlow-*.woff2` | [Barlow](https://github.com/jpt/barlow) | SIL Open Font License 1.1, see [`LICENSE-barlow`](frontend/vendor/LICENSE-barlow) |
| `frontend/vendor/stix-two*.woff2` | [STIX Two](https://github.com/stipub/stixfonts), reduced to the characters the pages use | SIL Open Font License 1.1, see [`LICENSE-stix-two`](frontend/vendor/LICENSE-stix-two) |

## Data that other people collected

All other data is made by the app itself, by chance and from a seed.

| Data | Where | From | Terms |
|---|---|---|---|
| 1797 handwritten digits of 8 × 8 dots | *Reading digits* and five more pages. Not in this repository, scikit-learn brings them | E. Alpaydin and C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The app divides the values by 16 and shuffles the rows |
| 52 places in Berlin | *Ants find the way*, in `backend/labs/ants.py` | `berlin52` by M. Grötschel in [TSPLIB](https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/), collected by G. Reinelt | The library states none |
| Furs of hares and lynx, 1900 to 1920 | *Finding the law*, in `backend/labs/law.py` | Records of the Hudson's Bay Company after C. G. Hewitt, *The Conservation of the Wild Life of Canada* (1921), as in a [case study of Stan](https://mc-stan.org/learn-stan/case-studies/lotka-volterra-predator-prey.html) | Counts from 1921. Nothing else was taken from the study |

## Data that other people collected

All other data is made by the app itself, by chance and from a seed.

| Data | Where | From | Terms |
|---|---|---|---|
| 1797 handwritten digits of 8 × 8 dots | *Reading digits* and five more pages. Not in this repository, scikit-learn brings them | E. Alpaydin and C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The app divides the values by 16 and shuffles the rows |
| 52 places in Berlin | *Ants find the way*, in `backend/labs/ants.py` | `berlin52` by M. Grötschel in [TSPLIB](https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/), collected by G. Reinelt | The library states none |
| Furs of hares and lynx, 1900 to 1920 | *Finding the law*, in `backend/labs/law.py` | Records of the Hudson's Bay Company after C. G. Hewitt, *The Conservation of the Wild Life of Canada* (1921), as in a [case study of Stan](https://mc-stan.org/learn-stan/case-studies/lotka-volterra-predator-prey.html) | Counts from 1921. Nothing else was taken from the study |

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
