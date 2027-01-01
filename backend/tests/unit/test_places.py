"""The equations at a place that somebody chooses in the picture of a lab.

As in test_told.py, the numbers in a formula give its result. Here it is also compared with what the
run itself shows at that place, and with what the step would have said while it was calculated.
"""

import numpy as np
import pytest
from test_told import check, usual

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


def path_at(frame, x, which=-1):
    """The height that the thickest solid line of a frame has at one of its own places near x."""
    curves = [one for one in frame.layers if one["kind"] == "lines" and one.get("width") == 2.5]
    path = np.array(curves[which]["paths"][0])
    return path[np.abs(path[:, 0] - x).argmin()]


@pytest.mark.parametrize("method", LABS["curves"].methods)
def test_a_curve_goes_through_the_value_at_a_place(method):
    frames = list(LABS["curves"].methods[method].run(usual("curves", method)))
    for k in some(frames):
        for x, _ in places(frames[k], 6, k):
            here, height = path_at(frames[k], x)
            # The run has drawn its line at these places, with four digits.
            exact = np.linspace(-1.6, 1.6, 161)[
                int(np.abs(np.linspace(-1.6, 1.6, 161) - here).argmin())
            ]
            asked = frames[k].ask(float(exact), 0.0)
            assert asked.at[1] == pytest.approx(height, abs=6e-5)
            assert asked.math[0]["total"]["value"] == asked.at[1]
