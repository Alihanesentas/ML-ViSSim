"""The solution of typed-in equations by classical numerical methods, to compare a network with.

One variable: Runge–Kutta from a beginning, or collocation between two ends. A time and a place:
differences in the place, and an integrator in the time. Two places: one large linear system.
What fits none of them has no reference, and the page says so.
"""

import warnings
from dataclasses import dataclass

import numpy as np

from core.graph import Program
from core.script import Script
from services.equations.notation import Told, spelled, understood

PLACES, SHEET, TIMES = 161, 81, 101
MOST_CALLS = 30_000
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


def key(name: str, by) -> str:
    return f"{name}·{''.join(sorted(by))}"


def _program(tree: tuple, unknowns, variables):
    """The numbers of a tree in which every slope of an unknown is a name of its own."""

    def flat(node, by=()):
        kind, *parts = node
        if kind == "name" and parts[0] in unknowns:
            return ("name", key(parts[0], by))
        if kind == "diff":
            inner = parts[0]
            if inner[0] in ("diff", "at") or (inner[0] == "name" and inner[1] in unknowns):
                return flat(inner, (*by, parts[1][1]))
            raise NoReference("a slope of more than the unknown itself")
        if by:
            raise NoReference("a slope of more than the unknown itself")
        if kind == "at":
            return flat(parts[0])
        return (kind, *(flat(one) if isinstance(one, tuple) else one for one in parts))

    script = Script("0", tuple(variables))
    return Program(script.graph, script.write(flat(tree), {}))


def _elsewhere(tree) -> bool:
    """Whether a value at another place is a part of it, as in u' = -u(t - 1)."""
    return isinstance(tree, tuple) and (tree[0] == "at" or any(map(_elsewhere, tree[1:])))


class Problem:
    def __init__(self, told: list[Told], unknowns, spans, constants: dict[str, float]):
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
        open_ = {n for one in used for n in one.names} - {*self.variables, *constants}
        if open_:
            raise NoReference(f"{min(open_)} is not a fixed number")
        if len(self.laws) != len(self.unknowns):
            raise NoReference("the number of equations and unknown functions differs")
        self.programs = [_program(one.tree, self.unknowns, self.variables) for one in self.laws]

    def order(self, name: str, by: str) -> int:
        return max(
            (letters.count(by) for law in self.laws for n, letters in law.slopes if n == name),
            default=0,
        )

    def solve(self) -> dict[str, Table]:
        if len(self.variables) == 1:
            return self._line()
        if len(self.variables) == 2 and "t" in self.variables:
            return self._in_time()
        if len(self.variables) == 2 and len(self.unknowns) == 1:
            return self._sheet()
        raise NoReference("more variables than the comparison can handle")

    def value(self, one: Told, moving: dict) -> tuple[str, tuple, np.ndarray]:
        """A condition as: this slope of this unknown has this value."""
        if len(one.slopes) != 1:
            raise NoReference("a condition with more than one slope")
        (name, by), *_ = one.slopes
        run, own = _program(one.tree, self.unknowns, self.variables), key(name, by)
        there = {n: self._number(tree) for n, tree in one.places.items()}
        values = self.constants | moving | there
        at = [np.asarray(run(values | {own: v}), dtype=float) for v in (0.0, 1.0, 2.0)]
        steep = at[1] - at[0]
        if np.any(np.abs(at[2] - 2 * at[1] + at[0]) > CLOSE) or np.any(np.abs(steep) < CLOSE):
            raise NoReference("a condition that is not linear")
        return name, by, -at[0] / steep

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
            raise NoReference("the solution runs away in this range")
        matrix = np.stack([left(np.eye(count)[k]) - zero for k in range(count)], axis=1)
        bent = left(np.full(count, 2.0)) - zero - 2 * matrix.sum(axis=1)
        if np.any(np.abs(bent) > 1e-6 * (1 + np.abs(zero))):
            raise NoReference("a highest slope that is not linear")
        moved = np.moveaxis(matrix.reshape(count, count, -1), -1, 0)
        if np.any(np.abs(np.linalg.det(moved)) < 1e-12):
            raise NoReference("a highest slope that disappears")
        found = np.linalg.solve(moved, -zero.reshape(count, -1).T[..., None])[..., 0]
        return found.T.reshape(count, *size)

    # ---- One variable

    def _line(self):
        from scipy.integrate import solve_bvp, solve_ivp

        by = self.variables[0]
        low, high = self.spans[by]
        orders = [self.order(name, by) for name in self.unknowns]
        if 0 in orders:
            raise NoReference("an unknown without a slope")
        state = [
            key(n, by * k) for n, o in zip(self.unknowns, orders, strict=True) for k in range(o)
        ]
        wanted = [key(n, by * o) for n, o in zip(self.unknowns, orders, strict=True)]
        ends = {n: k for k, n in enumerate(wanted)}

        def move(x, y):
            values = self.constants | {by: x} | dict(zip(state, y, strict=True))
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
                raise NoReference("a condition for the highest slope")
            given.append((state.index(key(name, letters)), place, float(value)))
        if len({(k, place) for k, place, _ in given}) != len(state) or len(given) != len(state):
            raise NoReference("the number of conditions does not fit")
        grid = np.linspace(low, high, 401)
        if all(abs(place - low) < 1e-9 for _, place, _ in given):
            start = np.zeros(len(state))
            for k, _place, value in given:
                start[k] = value
            found = solve_ivp(
                move, (low, high), start, method="LSODA", t_eval=grid, rtol=1e-8, atol=1e-10
            )
            if not found.success or found.y.shape[1] < grid.size:
                raise NoReference("the solution runs away in this range")
            y = found.y
        elif all(min(abs(place - low), abs(place - high)) < 1e-9 for _, place, _ in given):

            def edges(left, right):
                return np.array(
                    [(left if abs(p - low) < 1e-9 else right)[k] - v for k, p, v in given]
                )

            rough = np.linspace(low, high, 41)
            found = solve_bvp(move, edges, rough, np.zeros((len(state), 41)), tol=1e-6)
            if not found.success:
                raise NoReference("no solution was found between the two ends")
            y = found.sol(grid)
        else:
            raise NoReference("a condition inside of the range")
        return {n: Table({by: grid}, y[state.index(key(n, ""))]) for n in self.unknowns}

    # ---- A time and one place

    def _in_time(self):
        from scipy.integrate import solve_ivp

        by = next(name for name in self.variables if name != "t")
        (low, high), (begin, end) = self.spans[by], self.spans["t"]
        x = np.linspace(low, high, PLACES)
        h = x[1] - x[0]
        orders = [self.order(name, "t") for name in self.unknowns]
        if min(orders) < 1 or max(orders) > 2 or max(self.order(n, by) for n in self.unknowns) > 2:
            raise NoReference("orders above 2")
        for law in self.laws:
            for _name, letters in law.slopes:
                if {*letters} == {"t", by}:
                    raise NoReference("a mixed slope")
        starts, edges = {}, {}
        for one in self.given:
            if [*one.places] == ["t"]:
                name, letters, value = self.value(one, {by: x})
                if abs(self._number(one.places["t"]) - begin) > 1e-9 or {*letters} - {"t"}:
                    raise NoReference("a condition at another time than the beginning")
                starts[name, len(letters)] = np.broadcast_to(value, x.shape).astype(float)
            elif [*one.places] == [by]:
                name, letters, _ = self.value(one, {"t": begin})
                place = self._number(one.places[by])
                side = 0 if abs(place - low) < 1e-9 else -1 if abs(place - high) < 1e-9 else None
                if side is None or letters not in ((), (by,)):
                    raise NoReference("a condition that is not at an edge")
                edges[name, side] = (len(letters), one)
            else:
                raise NoReference("a condition at a single point")
        layout = [(n, k) for n, o in zip(self.unknowns, orders, strict=True) for k in range(o)]
        if {*layout} != {*starts}:
            raise NoReference("the beginning is not fully given")
        for name in self.unknowns:
            need = self.order(name, by)
            if need == 2 and not {(name, 0), (name, -1)} <= {*edges} or need == 1 and not edges:
                raise NoReference("the edges are not fully given")
        wanted = [key(n, "t" * o) for n, o in zip(self.unknowns, orders, strict=True)]

        def at_edges(t, name, u):
            u = u.copy()
            for side in (0, -1):
                if (name, side) not in edges:
                    continue
                slopes, one = edges[name, side]
                value = float(self.value(one, {"t": t})[2])
                if not slopes:
                    u[side] = value
                elif side == 0:
                    u[0] = (4 * u[1] - u[2] - 2 * h * value) / 3
                else:
                    u[-1] = (4 * u[-2] - u[-3] + 2 * h * value) / 3
            return u

        def move(t, flat):
            some = dict(zip(layout, flat.reshape(len(layout), PLACES), strict=True))
            values = self.constants | {by: x, "t": t}
            for name in self.unknowns:
                u = at_edges(t, name, some[name, 0])
                bend = np.zeros_like(u)
                bend[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / h**2
                bend[0], bend[-1] = 2 * bend[1] - bend[2], 2 * bend[-2] - bend[-3]
                values |= {key(name, ""): u, key(name, by): np.gradient(u, h, edge_order=2)}
                values[key(name, by * 2)] = bend
                if (name, 1) in some:
                    values[key(name, "t")] = some[name, 1]
            top = dict(zip(self.unknowns, self.highest(values, wanted), strict=True))
            return np.concatenate([some[n, 1] if (n, k + 1) in some else top[n] for n, k in layout])

        times = np.linspace(begin, end, TIMES)
        bands = _bands(len(layout))
        method = "BDF" if max(orders) == 1 else "RK45"
        more = {"jac_sparsity": bands} if method == "BDF" else {}
        found = solve_ivp(
            move,
            (begin, end),
            np.concatenate([starts[one] for one in layout]),
            method=method,
            t_eval=times,
            rtol=1e-6,
            atol=1e-8,
            **more,
        )
        if not found.success or not np.isfinite(found.y).all():
            raise NoReference("the solution runs away in this range")
        y = found.y.reshape(len(layout), PLACES, TIMES)
        tables = {}
        for name in self.unknowns:
            u = y[layout.index((name, 0))]
            u = np.column_stack([at_edges(t, name, u[:, k]) for k, t in enumerate(times)])
            values = u if self.variables[0] == by else u.T
            grids = {by: x, "t": times}
            tables[name] = Table({n: grids[n] for n in self.variables}, values)
        return tables

    # ---- Two places

    def _sheet(self):
        from scipy.sparse import csr_matrix, diags, eye, kron
        from scipy.sparse.linalg import spsolve

        name, names = self.unknowns[0], self.variables
        axes = [np.linspace(*self.spans[n], SHEET) for n in names]
        grids = np.meshgrid(*axes, indexing="ij")
        moving = {n: g.ravel() for n, g in zip(names, grids, strict=True)}
        ones, first, second = eye(SHEET), [], []
        for axis in axes:
            h = axis[1] - axis[0]
            first.append(diags([-1, 1], [-1, 1], shape=(SHEET, SHEET)) / (2 * h))
            second.append(diags([1, -2, 1], [-1, 0, 1], shape=(SHEET, SHEET)) / h**2)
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
            values = self.constants | moving | zeros | slopes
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
                raise NoReference("a condition that is not a value at an edge")
            here = np.take(places, end, axis=axis)
            system[here] = csr_matrix(eye(grids[0].size, format="csr")[here])
            right[here] = np.broadcast_to(value, right.shape)[here]
            edge.ravel()[here] = True
        around = np.ones_like(edge)
        around[1:-1, 1:-1] = False
        if not edge[around].all():
            raise NoReference("the edges are not fully given")
        found = spsolve(system.tocsr(), right).reshape(grids[0].shape)
        if not np.isfinite(found).all():
            raise NoReference("the system has no single solution")
        return {name: Table(dict(zip(names, axes, strict=True)), found)}


def _bands(count: int):
    from scipy.sparse import diags, kron

    # An edge that is a slope reaches over three places.
    near = diags([1] * 9, range(-4, 5), shape=(PLACES, PLACES))
    return kron(np.ones((count, count)), near)


def solve(texts, unknowns, spans, constants: dict[str, float]) -> dict[str, Table]:
    names = [name for name, _low, _high in spans]
    try:
        told = [understood(spelled(text, unknowns, names), unknowns) for text in texts]
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return Problem(told, unknowns, spans, constants).solve()
    except (np.linalg.LinAlgError, ValueError, ArithmeticError) as error:
        raise NoReference("the numerical methods have no answer") from error
