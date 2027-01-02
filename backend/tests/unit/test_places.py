"""The equations at a place that somebody chooses in the picture of a lab.

As in test_told.py, the numbers in a formula give its result. Here it is also compared with what the
run itself shows at that place, and with what the step would have said while it was calculated.
"""

import numpy as np
import pytest
from test_told import check, usual

from app import create_app
from core.told import packed
from labs import LABS

ASKING = [(lab, name) for lab, one in LABS.items() for name, m in one.methods.items() if m.asks]


def places(frame, count, seed=0):
    left, bottom, right, top = frame.box
    return np.random.default_rng(seed).uniform((left, bottom), (right, top), (count, 2))


def some(frames, most=4):
    """A few frames from the first to the last that can be asked."""
    able = [k for k, frame in enumerate(frames) if frame.ask]
    assert able, "no frame can be asked"
    return sorted({able[int(part * (len(able) - 1))] for part in np.linspace(0, 1, most)})


@pytest.mark.parametrize(("lab", "method"), ASKING)
def test_the_numbers_at_a_place_give_its_value(lab, method):
    run, plan = LABS[lab].methods[method].run, usual(lab, method)
    frames = list(run(plan))
    wanted = {k: places(frames[k], 4, k) for k in some(frames)}
    later = {k: [frames[k].ask(*map(float, at)) for at in wanted[k]] for k in wanted}
    for answers in later.values():
        for asked in answers:
            assert check(asked.math) >= 2, asked.what
            assert asked.what and np.isfinite(asked.at).all()
            assert len(str(packed(asked.math))) < 900_000
    # It does not matter whether the method has gone on in the meantime.
    for k, frame in enumerate(run(usual(lab, method))):
        for at, before in zip(wanted.get(k, ()), later.get(k, ()), strict=True):
            assert packed(frame.ask(*map(float, at)).math) == packed(before.math)


def ran(lab, method, **other):
    return list(LABS[lab].methods[method].run(usual(lab, method, **other)))


def total(asked, k=0):
    return asked.math[k]["total"]["value"]


def rows(asked, k=0):
    return [row["value"] for row in asked.math[k]["rows"]]


def layer(frame, kind, **wanted):
    """The last layer of this kind that has these values."""
    fits = [
        one
        for one in frame.layers
        if one["kind"] == kind and all(one.get(name) == value for name, value in wanted.items())
    ]
    return fits[-1]


@pytest.mark.parametrize("method", LABS["curves"].methods)
def test_a_curve_goes_through_the_value_at_a_place(method):
    frames = ran("curves", method)
    for k in some(frames):
        path = np.array(layer(frames[k], "lines", width=2.5)["paths"][0])
        for at in np.random.default_rng(k).integers(len(path), size=6):
            x = float(np.linspace(-1.6, 1.6, 161)[at])
            asked = frames[k].ask(x, 0.0)
            assert asked.at == (x, total(asked)) and total(asked) == pytest.approx(
                path[at, 1], abs=6e-5
            )


@pytest.mark.parametrize("method", LABS["unusual"].methods)
def test_a_point_is_flagged_if_its_score_says_so(method):
    frames = ran("unusual", method)
    for k in some(frames, 3):
        flagged = layer(frames[k], "dots", color=4, ring=True)["at"]
        others = [
            at for at in layer(frames[k], "dots", color="ink", size=0.8)["at"] if at not in flagged
        ]
        for group, sign in ((flagged, 1), (others[::20], -1)):
            for x, y in group:
                asked = frames[k].ask(x, y)
                assert asked.what.startswith("Point") and sign * rows(asked, -1)[0] > -1e-9


@pytest.mark.parametrize("method", ["flow", "kernels"])
def test_the_density_at_a_place_is_the_one_of_the_picture(method):
    frames = ran("making", method, **({"steps": 40} if method == "flow" else {}))
    line = np.linspace(-2.2, 2.2, 45)
    for k in some(frames, 3):
        high = np.reshape(layer(frames[k], "cells")["values"], (45, 45))

        def log_density(row, column, frame=frames[k]):
            asked = frame.ask(float(line[column]), float(-line[row]))
            return total(asked, 1) if method == "flow" else rows(asked, 1)[0]

        most = log_density(*np.unravel_index(high.argmax(), high.shape))
        for row, column in np.random.default_rng(k).integers(45, size=(8, 2)):
            shown = np.exp((log_density(row, column) - most) / 2)
            assert shown == pytest.approx(high[row, column], abs=2e-4)


def test_a_point_is_decoded_where_the_picture_draws_it():
    frames = ran("making", "vae", steps=60)
    for k in some(frames, 3):
        for (x, y), again in layer(frames[k], "lines", width=0.8)["paths"][::90]:
            asked = frames[k].ask(x, y)
            ends = [
                one["total"]["value"]
                for one in asked.math
                if one.get("total", {}).get("text") in ("y_1", "y_2")
            ]
            assert ends == pytest.approx(again, abs=6e-5)


def test_the_closest_clusters_are_merged_next():
    frames = ran("nearness", "joining", rows=40)
    for link in LABS["nearness"].methods["joining"].settings[0].options:
        frames = ran("nearness", "joining", rows=40, link=link)
        x = np.concatenate(
            [one["at"] for one in frames[0].layers if one["kind"] == "dots" and len(one["at"])]
        )
        for k in (1, len(frames) // 2, len(frames) - 2):
            best = min(min(rows(frames[k].ask(*at), -1)) for at in x)
            assert best == pytest.approx(frames[k + 1].marks["distance of the merge"], rel=1e-3)


@pytest.mark.parametrize("window", ["soft", "sharp"])
def test_a_walker_goes_where_its_sums_say(window):
    frames = ran("nearness", "uphill", window=window, rows=60)
    now, after = (layer(frame, "dots", color="ink")["at"] for frame in frames[1:3])
    for at, new in list(zip(now, after, strict=True))[::6]:
        asked = frames[1].ask(*at)
        # Another walker may stand on the same spot, and it goes to the same place.
        assert [total(asked), total(asked, 1)] == pytest.approx(new, abs=1e-3)


def test_an_eigenvector_has_the_shown_value_at_a_point():
    frames = ran("nearness", "spectral")
    for k in (2, 3, 4):
        points = layer(frames[k], "dots")
        for i in range(0, len(points["at"]), 30):
            assert total(frames[k].ask(*points["at"][i])) == pytest.approx(
                points["tone"][i], abs=1e-9
            )
    asked = frames[-1].ask(0.0, 0.0)
    assert next(row for row in asked.math[0]["rows"] if row.get("best"))["value"] == min(
        rows(asked)
    )


def test_the_start_of_the_world_is_worth_what_the_page_says():
    for method in ("actor_critic", "double_q", "monte_carlo"):
        for frame in ran("world", method, episodes=40)[::9]:
            asked = frame.ask(0.5, 0.5)
            assert asked.what == "Cell in row 4, column 1"
            assert total(asked, 1) == pytest.approx(frame.marks["expected return"]["now"])


@pytest.mark.parametrize("method", ["system", "colony", "limits"])
def test_an_ant_smells_the_pheromone_that_was_left(method):
    frame = ran("ants", method, tours=200)[-1]
    told = next(one for one in frame.math if one["lead"].startswith("Pheromone on the edge"))
    a, b = (int(word) for word in told["lead"].replace(",", "").split() if word.isdigit())
    asked = frame.ask(*layer(frame, "dots", color="ink")["at"][a - 1])
    [row] = [row for row in asked.math[1]["rows"] if f"τ_{b}" in row["given"]]
    assert row["given"][f"τ_{b}"] == pytest.approx(told["rows"][-1]["value"])


@pytest.mark.parametrize("method", LABS["ties"].methods)
def test_a_node_gets_the_class_and_the_size_it_is_drawn_with(method):
    frames = ran("ties", method)
    for k in some(frames, 3):
        nodes = next(one for one in frames[k].layers if one["kind"] == "dots")
        for i in range(0, len(nodes["at"]), 9):
            asked = frames[k].ask(*nodes["at"][i])
            if method == "importance":
                size = np.clip(np.sqrt(total(asked) * len(nodes["at"])) * 1.5, 0.25, 6)
                assert size == pytest.approx(nodes["size"][i])
                continue
            if method == "convolution":
                sure, name = rows(asked, -1)[0], asked.math[-1]["rows"][0]["text"].split(" = ")[0]
                assert name == f"P_{nodes['color'][i]}"
            elif asked.math[-1].get("choice"):
                sure = max(rows(asked, -1))
            else:
                continue  # no label has reached it yet
            assert 0.25 + 0.75 * sure == pytest.approx(nodes["alpha"][i])


@pytest.mark.parametrize("method", LABS["memory"].methods)
def test_a_moment_has_the_shown_output_and_state(method):
    frames = ran("memory", method, steps=20)
    for k in some(frames, 3):
        said, states = layer(frames[k], "lines", width=2.5)["paths"][0], layer(frames[k], "cells")
        table = np.reshape(states["values"], (states["rows"], states["columns"]))
        for t in (0, 7, 25, 39):
            assert total(frames[k].ask(t, 0.5)) == pytest.approx(said[t][1], abs=6e-5)
            for j in (0, len(table) - 1):
                asked = frames[k].ask(t, -1.95 - (j + 0.5) * 1.55 / len(table))
                assert asked.what == f"Neuron {j + 1}, moment {t + 1}"
                state = next(
                    row["value"]
                    for one in asked.math
                    for row in one["rows"]
                    if row["text"].startswith("h = ")
                )
                assert state == pytest.approx(table[j, t], abs=6e-5)


def test_a_place_is_asked_for_over_the_api():
    client = create_app().test_client()
    body = {"method": "gp", "frame": 5, "at": [0.3, 0]}
    answer = client.post("/ask_lab/curves", json=body).get_json()
    frame = client.post("/run_lab/curves", json={"method": "gp"}).get_json()["frames"][5]
    assert frame["asks"] and answer["what"] == "x = 0.3" and answer["at"][0] == 0.3
    assert len(answer["math"][0]["rows"]) == 5  # so many points are known at this step
    wrong = ({"frame": 999}, {"frame": 0}, {"at": None}, {"at": [1]}, {"at": [1, "a"]})
    for other in wrong:
        assert client.post("/ask_lab/curves", json=body | other).status_code == 400
    assert client.post("/ask_lab/zoo", json={"at": [0, 0]}).status_code == 400
