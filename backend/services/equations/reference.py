"""The solution of typed-in equations by classical numerical methods, to compare a network with.

One variable: Runge–Kutta from a beginning, or collocation between two ends. A time and a place:
differences in the place, and an integrator in the time. Two places: one large linear system.
What fits none of them has no reference, and the page says so.

Every solution is calculated a second time, coarser. Where the two differ, a finer one follows, and
if that does not settle it either, there is no reference: a wrong one would blame the network.
"""

import warnings
from dataclasses import dataclass

import numpy as np

from core.graph import Program
from services.equations.flat import Flat, key
from services.equations.notation import Told, spelled, understood

# The grids, from the coarsest to the finest: a line, a place with a time, two places.
LINES = (201, 401, 801, 1601, 3201, 6401)
STRIPS = ((81, 51), (161, 101), (321, 201))
SHEETS = (41, 81, 161)
# How far two grids may differ, as a part of the height of the solution, at 99 of 100 places. A
# corner where the beginning and the edge contradict each other is steep on every grid.
APART, MOST_PLACES = 0.01, 0.99
MOST_CALLS = 30_000
# A push that lasts only for a moment must not fall between two steps.
STRIDES = 100
CLOSE = 1e-7
LARGEST = 1e9


class NoReference(Exception):
    """Why there is no solution to compare with."""


@dataclass
class Table:
    """Values on a grid. `axes` has the places of every variable."""

    axes: dict[str, np.ndarray]
    values: np.ndarray

    def __call__(self, columns: dict) -> np.ndarray:
        from scipy.interpolate import RegularGridInterpolator

        find = RegularGridInterpolator(tuple(self.axes.values()), self.values, bounds_error=False)
        return find(np.column_stack([columns[name] for name in self.axes]))

    def told(self) -> dict:
        return {
            "axes": [{"name": n, "values": x.tolist()} for n, x in self.axes.items()],
            "values": self.values.ravel().tolist(),
        }


def _program(tree: tuple, unknowns, variables, series=None) -> Program:
    """The numbers of a tree in which every slope of an unknown is a name of its own.

    Where a condition holds is not a part of it: whoever calculates it has to give those values.
    """
    return Flat(unknowns, variables, series).program(_without_place(tree))


def _without_place(tree):
    if not isinstance(tree, tuple):
        return tree
    return _without_place(tree[1]) if tree[0] == "at" else tuple(map(_without_place, tree))


def _elsewhere(tree) -> bool:
    """Whether a value at another place is a part of it, as in u' = -u(t - 1)."""
    return isinstance(tree, tuple) and (tree[0] == "at" or any(map(_elsewhere, tree[1:])))


class Problem:
    """`series` are values from a table: for a name the variable, its places and the values."""

    def __init__(self, told: list[Told], unknowns, spans, constants, series=None):
        self.series = series or {}
        self.unknowns, self.spans = list(unknowns), {n: (low, high) for n, low, high in spans}
        self.variables, self.constants, self.calls = list(self.spans), constants, 0
        # What compares with measurements says nothing about the solution itself.
        told = [one for one in told if "y" not in one.names]
        laws = [one for one in told if one.free]
        # What somebody adds behind the laws is one more part of the cost, not of the problem.
        self.laws = laws[: len(self.unknowns)]
        if any(_elsewhere(one.tree) for one in self.laws):
            raise NoReference("an equation that looks at another place or time")
        self.given = [one for one in told if not one.free]
        used = [*self.laws, *(one for one in told if not one.free)]
        open_ = {n for one in used for n in one.names} - {*self.variables, *constants, *self.series}
        if open_:
            raise NoReference(f"{min(open_)} is not a fixed number")
        if len(self.laws) != len(self.unknowns):
            raise NoReference("the number of equations and unknown functions differs")
        self.programs = [self._program(one.tree) for one in self.laws]

    def _program(self, tree) -> Program:
        by = {name: variable for name, (variable, *_) in self.series.items()}
        return _program(tree, self.unknowns, self.variables, by)

    def _known(self, places: dict) -> dict:
        """The numbers that are given, with what a table says at these places."""
        found = self.constants | places
        for name, (variable, at, values) in self.series.items():
            if variable in places:
                found[name] = np.interp(places[variable], at, values)
        return found

    def order(self, name: str, by: str) -> int:
        return max(
            (letters.count(by) for law in self.laws for n, letters in law.slopes if n == name),
            default=0,
        )

    def solve(self) -> dict[str, Table]:
        if len(self.variables) == 1:
            return self._line()
        if len(self.variables) == 2 and "t" in self.variables:
            return self._settled(self._in_time, STRIPS)
        if len(self.variables) == 2 and len(self.unknowns) == 1:
            return self._settled(self._sheet, SHEETS)
        raise NoReference("more variables than the comparison can handle")

    def value(self, one: Told, moving: dict) -> tuple[str, tuple, np.ndarray]:
        """A condition as: this slope of this unknown has this value."""
        if len(one.slopes) != 1:
            raise NoReference("a condition with more than one derivative")
        (name, by), *_ = one.slopes
        run, own = self._program(one.tree), key(name, by)
        there = {n: self._number(tree) for n, tree in one.places.items()}
        values = self._known(moving | there)
        at = [np.asarray(run(values | {own: v}), dtype=float) for v in (0.0, 1.0, 2.0)]
        steep = at[1] - at[0]
        if np.any(np.abs(at[2] - 2 * at[1] + at[0]) > CLOSE) or np.any(np.abs(steep) < CLOSE):
            raise NoReference("a condition that is not linear")
        return name, by, -at[0] / steep

    def _settled(self, calculate, grids, places=MOST_PLACES) -> dict[str, Table]:
        """The first solution that hardly differs from the one on the next coarser grid.

        The methods are of second order, so its own error is about a third of that difference.
        """
        before = calculate(grids[0])
        for grid in grids[1:]:
            self.calls = 0
            now = calculate(grid)
            # A line is cheap to refine, so it may ask for all places, until the last grid.
            wanted = MOST_PLACES if grid == grids[-1] else places
            if all(_agree(before[name], now[name], wanted) for name in now):
                return now
            before = now
        raise NoReference("a solution that changes with the grid it is calculated on")

    def _number(self, tree) -> float:
        value = _program(tree, (), ())(self.constants)
        return float(value)

    def highest(self, values: dict, wanted: list[str]) -> np.ndarray:
        """The highest slopes, for which every law has to be linear."""
        self.calls += 1
        if self.calls > MOST_CALLS:
            raise NoReference("the calculation takes too long")
        size = np.broadcast_shapes(*(np.shape(v) for v in values.values()), ())
        count = len(wanted)

        def left(slopes):
            named = {n: s for n, s in zip(wanted, slopes, strict=True)}
            return np.stack(
                [
                    np.broadcast_to(np.asarray(run(values | named), float), size)
                    for run in self.programs
                ]
            )

        zero = left(np.zeros(count))
        if not (np.abs(zero) < LARGEST).all():
            raise NoReference("the solution diverges in this range")
        matrix = np.stack([left(np.eye(count)[k]) - zero for k in range(count)], axis=1)
        bent = left(np.full(count, 2.0)) - zero - 2 * matrix.sum(axis=1)
        if np.any(np.abs(bent) > 1e-6 * (1 + np.abs(zero))):
            raise NoReference("a highest derivative that is not linear")
        moved = np.moveaxis(matrix.reshape(count, count, -1), -1, 0)
        if np.any(np.abs(np.linalg.det(moved)) < 1e-12):
            raise NoReference("a highest derivative that vanishes")
        found = np.linalg.solve(moved, -zero.reshape(count, -1).T[..., None])[..., 0]
        return found.T.reshape(count, *size)

    # ---- One variable

    def _line(self):
        from scipy.integrate import solve_bvp, solve_ivp

        by = self.variables[0]
        low, high = self.spans[by]
        orders = [self.order(name, by) for name in self.unknowns]
        if 0 in orders:
            raise NoReference("an unknown without a derivative")
        state = [
            key(n, by * k) for n, o in zip(self.unknowns, orders, strict=True) for k in range(o)
        ]
        wanted = [key(n, by * o) for n, o in zip(self.unknowns, orders, strict=True)]
        ends = {n: k for k, n in enumerate(wanted)}

        def move(x, y):
            values = self._known({by: x}) | dict(zip(state, y, strict=True))
            top = self.highest(values, wanted)
            nexts = []
            for name in state:
                up = name + by
                nexts.append(top[ends[up]] if up in ends else values[up])
            return np.array(nexts)

        given = []
        for one in self.given:
            name, letters, value = self.value(one, {})
            place = self._number(one.places[by])
            if key(name, letters) not in state:
                raise NoReference("a condition for the highest derivative")
            given.append((state.index(key(name, letters)), place, float(value)))
        if len({(k, place) for k, place, _ in given}) != len(state) or len(given) != len(state):
            raise NoReference("the number of conditions does not fit")
        ends_of = [min(abs(place - low), abs(place - high)) for _, place, _ in given]
        if all(abs(place - low) < 1e-9 for _, place, _ in given):
            start = np.zeros(len(state))
            for k, _place, value in given:
                start[k] = value

            def answer(loose):
                self.calls = 0
                found = solve_ivp(
                    move,
                    (low, high),
                    start,
                    method="LSODA",
                    dense_output=True,
                    rtol=1e-8 * loose,
                    atol=1e-10 * loose,
                    max_step=(high - low) / STRIDES,
                )
                if not found.success:
                    raise NoReference("the solution diverges in this range")
                return found.sol

        elif max(ends_of) < 1e-9:

            def edges(left, right):
                return np.array(
                    [(left if abs(p - low) < 1e-9 else right)[k] - v for k, p, v in given]
                )

            def answer(loose):
                self.calls = 0
                rough = np.linspace(low, high, 41)
                begin = np.zeros((len(state), 41))
                found = solve_bvp(move, edges, rough, begin, tol=1e-6 * loose, max_nodes=5000)
                if not found.success:
                    raise NoReference("no solution was found between the two ends")
                return found.sol

        else:
            raise NoReference("a condition inside of the range")

        def on(count, found):
            grid = np.linspace(low, high, count)
            y = found(grid)
            return {n: Table({by: grid}, y[state.index(key(n, ""))]) for n in self.unknowns}

        careful = answer(1)
        rough, fine = on(LINES[-1], answer(100)), on(LINES[-1], careful)
        if not all(_agree(rough[n], fine[n], MOST_PLACES) for n in self.unknowns):
            raise NoReference("a solution that is too sensitive to rounding errors")
        # Now only the straight lines between the places are in question.
        return self._settled(lambda count: on(count, careful), LINES, 1)

    # ---- A time and one place

    def _in_time(self, grid):
        from scipy.integrate import solve_ivp

        by = next(name for name in self.variables if name != "t")
        (low, high), (begin, end) = self.spans[by], self.spans["t"]
        many, moments = grid
        x = np.linspace(low, high, many)
        h = x[1] - x[0]
        orders = [self.order(name, "t") for name in self.unknowns]
        if min(orders) < 1 or max(orders) > 2 or max(self.order(n, by) for n in self.unknowns) > 2:
            raise NoReference("orders above 2")
        for law in self.laws:
            for _name, letters in law.slopes:
                if {*letters} == {"t", by}:
                    raise NoReference("a mixed derivative")
        starts, edges = {}, {}
        for one in self.given:
            if [*one.places] == ["t"]:
                name, letters, value = self.value(one, {by: x})
                if abs(self._number(one.places["t"]) - begin) > 1e-9 or {*letters} - {"t"}:
                    raise NoReference("a condition at another time than the initial one")
                starts[name, len(letters)] = np.broadcast_to(value, x.shape).astype(float)
            elif [*one.places] == [by]:
                place = self._number(one.places[by])
                side = 0 if abs(place - low) < 1e-9 else -1 if abs(place - high) < 1e-9 else None
                names = {name for name, _letters in one.slopes}
                if side is None or any(some not in ((), (by,)) for _n, some in one.slopes):
                    raise NoReference("a condition that is not at a boundary")
                if len(names) > 1:
                    raise NoReference("a boundary condition that couples two unknown functions")
                if len(one.slopes) > 1 or not self._straight(one, begin):
                    # The flow through an edge, such as -K(u) u_x = q.
                    edges[names.pop(), side] = (None, self._program(one.tree))
                else:
                    name, letters, _ = self.value(one, {"t": begin})
                    edges[name, side] = (len(letters), one)
            else:
                raise NoReference("a condition at a single point")
        layout = [(n, k) for n, o in zip(self.unknowns, orders, strict=True) for k in range(o)]
        if {*layout} != {*starts}:
            raise NoReference("incomplete initial conditions")
        for name in self.unknowns:
            need = self.order(name, by)
            if need == 2 and not {(name, 0), (name, -1)} <= {*edges} or need == 1 and not edges:
                raise NoReference("incomplete boundary conditions")
        wanted = [key(n, "t" * o) for n, o in zip(self.unknowns, orders, strict=True)]

        def at_edges(t, name, u):
            u = u.copy()
            for side in (0, -1):
                if (name, side) not in edges:
                    continue
                slopes, one = edges[name, side]
                if slopes is None:
                    continue
                value = float(self.value(one, {"t": t})[2])
                if not slopes:
                    u[side] = value
                elif side == 0:
                    u[0] = (4 * u[1] - u[2] - 2 * h * value) / 3
                else:
                    u[-1] = (4 * u[-2] - u[-3] + 2 * h * value) / 3
            return u

        def move(t, flat):
            some = dict(zip(layout, flat.reshape(len(layout), many), strict=True))
            values = self._known({by: x, "t": t})
            for name in self.unknowns:
                u = at_edges(t, name, some[name, 0])
                bend = np.zeros_like(u)
                bend[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / h**2
                bend[0], bend[-1] = 2 * bend[1] - bend[2], 2 * bend[-2] - bend[-3]
                steep = _slope_along(u, h)
                for side in (0, -1):
                    if edges.get((name, side), (0,))[0] is None:
                        # One more place outside of the edge, which gives it the slope it needs.
                        run = edges[name, side][1]
                        steep[side] = s = self._slope_at(run, name, by, t, x[side], u[side])
                        inner = (u[1] - u[0]) / h if side == 0 else (u[-1] - u[-2]) / h
                        bend[side] = 2 * (inner - s) / h * (1 if side == 0 else -1)
                values |= {key(name, ""): u, key(name, by): steep}
                values[key(name, by * 2)] = bend
                if (name, 1) in some:
                    values[key(name, "t")] = some[name, 1]
            top = dict(zip(self.unknowns, self.highest(values, wanted), strict=True))
            return np.concatenate([some[n, 1] if (n, k + 1) in some else top[n] for n, k in layout])

        times = np.linspace(begin, end, moments)
        bands = _bands(len(layout), many)
        # Friction makes the system stiff. Pure motion is not, and BDF would shake it up instead.
        friction = max(self.order(n, by) for n in self.unknowns) == 2
        method = "BDF" if max(orders) == 1 and friction else "RK45"
        more = {"jac_sparsity": bands} if method == "BDF" else {}
        found = solve_ivp(
            move,
            (begin, end),
            np.concatenate([starts[one] for one in layout]),
            method=method,
            t_eval=times,
            rtol=1e-6,
            atol=1e-8,
            max_step=(end - begin) / STRIDES,
            **more,
        )
        if not found.success or not np.isfinite(found.y).all():
            raise NoReference("the solution diverges in this range")
        y = found.y.reshape(len(layout), many, moments)
        tables = {}
        for name in self.unknowns:
            u = y[layout.index((name, 0))]
            u = np.column_stack([at_edges(t, name, u[:, k]) for k, t in enumerate(times)])
            values = u if self.variables[0] == by else u.T
            grids = {by: x, "t": times}
            tables[name] = Table({n: grids[n] for n in self.variables}, values)
        return tables

    def _straight(self, one: Told, begin: float) -> bool:
        try:
            self.value(one, {"t": begin})
        except NoReference:
            return False
        return True

    def _slope_at(self, run, name, by, t, place, value) -> float:
        """The slope an edge has to have when the unknown has this value there."""
        known = self._known({by: place, "t": t}) | {key(name, ""): value}
        off = [float(run(known | {key(name, by): slope})) for slope in (0.0, 1.0, 2.0)]
        steep = off[1] - off[0]
        if not np.isfinite(off).all() or abs(steep) < 1e-300:
            raise NoReference("a boundary condition without the derivative there")
        if abs(off[2] - 2 * off[1] + off[0]) > 1e-6 * (abs(off[0]) + abs(steep)):
            raise NoReference("a boundary condition that is not linear in the derivative")
        return -off[0] / steep

    # ---- Two places

    def _sheet(self, many):
        from scipy.sparse import csr_matrix, diags, eye, kron
        from scipy.sparse.linalg import spsolve

        name, names = self.unknowns[0], self.variables
        axes = [np.linspace(*self.spans[n], many) for n in names]
        grids = np.meshgrid(*axes, indexing="ij")
        moving = {n: g.ravel() for n, g in zip(names, grids, strict=True)}
        ones, first, second = eye(many), [], []
        for axis in axes:
            h = axis[1] - axis[0]
            first.append(diags([-1, 1], [-1, 1], shape=(many, many)) / (2 * h))
            second.append(diags([1, -2, 1], [-1, 0, 1], shape=(many, many)) / h**2)
        a, b = names
        matrices = {
            (): kron(ones, ones),
            (a,): kron(first[0], ones),
            (b,): kron(ones, first[1]),
            (a, a): kron(second[0], ones),
            (b, b): kron(ones, second[1]),
            tuple(sorted((a, b))): kron(first[0], first[1]),
        }
        used = [letters for _n, letters in self.laws[0].slopes]
        if any(one not in matrices for one in used):
            raise NoReference("orders above 2")
        zeros = {key(name, one): 0.0 for one in used}

        def at(slopes):
            values = self._known(moving) | zeros | slopes
            return np.broadcast_to(np.asarray(self.programs[0](values), float), grids[0].size)

        rest = at({})
        parts = {one: at({key(name, one): 1.0}) - rest for one in used}
        test = at({key(name, one): 2.0 for one in used}) - rest - 2 * sum(parts.values())
        if np.any(np.abs(test) > 1e-6):
            raise NoReference("an equation that is not linear")
        system = sum(diags(parts[one]) @ matrices[one] for one in used).tolil()
        right, edge = -rest.copy(), np.zeros(grids[0].shape, bool)
        places = np.arange(grids[0].size).reshape(grids[0].shape)
        for one in self.given:
            if len(one.places) != 1:
                raise NoReference("a condition at a single point")
            (by, tree), *_ = one.places.items()
            side, axis = self._number(tree), names.index(by)
            _name, letters, value = self.value(one, moving)
            end = next((k for k in (0, -1) if abs(axes[axis][k] - side) < 1e-9), None)
            if end is None or letters:
                raise NoReference("a condition that is not a value at a boundary")
            here = np.take(places, end, axis=axis)
            system[here] = csr_matrix(eye(grids[0].size, format="csr")[here])
            right[here] = np.broadcast_to(value, right.shape)[here]
            edge.ravel()[here] = True
        around = np.ones_like(edge)
        around[1:-1, 1:-1] = False
        if not edge[around].all():
            raise NoReference("incomplete boundary conditions")
        found = spsolve(system.tocsr(), right).reshape(grids[0].shape)
        if not np.isfinite(found).all():
            raise NoReference("a system without a unique solution")
        return {name: Table(dict(zip(names, axes, strict=True)), found)}


def _agree(coarse: Table, fine: Table, places: float) -> bool:
    """Whether the coarse table, read between its places as well, says the same as the fine one."""
    columns = dict(zip(fine.axes, np.meshgrid(*fine.axes.values(), indexing="ij"), strict=True))
    said = coarse({name: grid.ravel() for name, grid in columns.items()})
    off = np.abs(said - fine.values.ravel())
    # A solution that stays the same has no height of its own, only rounding.
    height = max(np.ptp(fine.values), 1e-6 * np.abs(fine.values).max())
    return bool(np.quantile(off, places) <= APART * height)


def _slope_along(u: np.ndarray, h: float) -> np.ndarray:
    """The slope from four neighbours, and from fewer next to the edges."""
    slope = np.gradient(u, h, edge_order=2)
    slope[2:-2] = (8 * (u[3:-1] - u[1:-3]) - (u[4:] - u[:-4])) / (12 * h)
    return slope


def _bands(count: int, places: int):
    from scipy.sparse import diags, kron

    # An edge that is a slope reaches over three places.
    near = diags([1] * 9, range(-4, 5), shape=(places, places))
    return kron(np.ones((count, count)), near)


def solve(texts, unknowns, spans, constants, known=None, series=None) -> dict[str, Table]:
    """`known` are functions of somebody's own, and `series` values from a table."""
    names = [name for name, _low, _high in spans]
    try:
        told = [understood(spelled(text, unknowns, names), unknowns, known=known) for text in texts]
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return Problem(told, unknowns, spans, constants, series).solve()
    except (np.linalg.LinAlgError, ValueError, ArithmeticError) as error:
        raise NoReference("the numerical methods have no answer") from error
