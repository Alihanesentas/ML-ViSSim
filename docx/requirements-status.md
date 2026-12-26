# What is done of the requirements

The requirements are those of `RAD.docx` (section 3) and the services of `SSD.docx` (section 4).
"Web" is `WebFrontend/`, "Unity" is `UnityFrontend/`. Unity was read, not run, for this table.

## Functional requirements

| Requirement | Web | Unity | Checked by |
|---|---|---|---|
| FR-1.1 Choose the data first | yes, a default is there from the start | default data only | `test_model_follows_the_data` |
| FR-1.2 Import or generate data | yes, CSV, four patterns or a typed-in formula | no | `test_own_table`, `test_data.py` |
| FR-1.3 Settings for generated data | points, noise, outliers, seed | no | `test_data.py` |
| FR-1.4 Confirm the data | **differs:** new data is used at once | no | |
| FR-2.1, 2.2 Choose a model | 8 with a surface, 3 without, and any typed-in function | straight line only | `test_models.py`, `test_settings.py` |
| FR-3.1, 3.3 Choose an algorithm | 9, from Newton to brute force, and any typed-in rule | fixed in the code | `test_system.py` |
| FR-3.2 Only algorithms that fit the model | yes | no | `test_system.py` |
| FR-4.1, 4.2 Settings with good defaults | yes, the learning rate suits the data | fixed in the code | `test_system.py` |
| FR-5.1, 5.2 Choose the picture | 3D or 2D, see-through or solid, true or compressed height; 3D is preselected | 3D only | by eye |
| FR-6.1 Start, pause, step, reset | yes, and backwards | start, pause, step | `test_playback` |
| FR-6.2 Step, cost and variables live | yes, with slope, epoch and distance to the lowest cost | yes, in the log | `test_playback` |
| FR-6.3 The path on the surface | yes | a ball without a path | by eye |
| FR-6.4 Rotate, move, zoom | yes | rotate and zoom | by eye |
| FR-7.1 to 7.3 Compare algorithms | up to 3 at once, and from 144 starts | no | `test_comparing_and_reloading`, `test_walking_from_many_starts` |

## Other requirements

| Requirement | State |
|---|---|
| NFR-01 Little delay | A whole run is calculated before it is played, so no step waits for the backend. 300 steps take up to 0.08 s with 200 rows and 2.1 s with 100,000 (M1). |
| NFR-02 Smooth pictures | 60 frames per second while three algorithms play and the camera turns (1440 x 900 at double resolution, M1). |
| NFR-03 Comparing does not block | The calculation runs in the backend, and the page stays usable. |
| NFR-04 Usable without a manual | Seven examples explain what to look for. Not tried with students yet. |
| NFR-05 Unavailable options are disabled | yes |
| NFR-06 Defaults for everything | yes |
| NFR-07 Calculations in Python | yes, for both clients |
| NFR-08 Pictures in Unity | **differs:** the web client can do more than the Unity client. The document should name both. |
| NFR-09 A fast, stable interface | HTTP with JSON, only on this computer. 39,000 random requests caused no server error. |
| NFR-10 New models and algorithms | One class and one line in a list. They appear in `/catalog`, and so in the web client, by themselves. |
| NFR-11 Bad input and overflow | A message says what is wrong. A walk that diverges ends with a note, and all steps before it stay. |

## Services of the design document

| Service | Request |
|---|---|
| GenerateSyntheticData | `POST /generate_data` |
| LoadUserData | `POST /import_data` |
| GetCostSurfaceData | `GET /get_cost_surface` (mesh), `GET /cost_grid` (lists) |
| RunSimulation | `POST /run_simulation` |
| CalculateNextStep | `POST /calculate_next_step` |
| RunHyperparameterSearch | `POST /search_hyperparameter`, and `POST /search_learning_rate` for models with a surface |

## Still open

- **One application (SSD 1.2 and 3.2):** there is no packaged program. `start.py` starts everything, but
  needs Python. Unity does not start the backend itself, and shows no message when it is missing.
- **ODD.docx** has headings but no text.
