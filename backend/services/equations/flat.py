"""A law as one calculation with numbers: every slope of an unknown becomes a name of its own.

    diff(K(u) * diff(u, x), x)   ->   K'(u) * u·x * u·x + K(u) * u·xx

The rules of slopes are applied to whatever stands around the unknown, so coefficients may depend
on the place, the time and the unknown itself. A name says which slope it is, and where: "u·xx" is
the second slope in x at the place itself, and "u·x@2" a first slope at the place number 2.
"""

from core.errors import InvalidInput
from core.graph import Program
from core.script import Script


def key(name: str, by) -> str:
    return f"{name}·{''.join(sorted(by))}"


class Flat(Script):
    """Writes trees. `met` tells for every name of a slope its unknown, its letters and its place.

    `series` are names whose values come from a table, with the variable they are listed by. How
    they change between the lines of the table is not known, so they have no slope in it.
    """

    def __init__(self, unknowns, variables, series: dict[str, str] | None = None):
        super().__init__("0", tuple(variables))
        self.unknowns, self.series = tuple(unknowns), series or {}
        here = tuple(self.graph.name(name) for name in self.columns)
        self.places: list[tuple[int, ...]] = [here]
        self.met: dict[str, tuple[str, str, int]] = {}

    def program(self, tree: tuple) -> Program:
        return Program(self.graph, self.write(tree, {}))

    def _slope_name(self, name: str, by, place: int) -> int:
        word = key(name, by) + (f"@{place}" if place else "")
        self.met[word] = (name, "".join(sorted(by)), place)
        return self.graph.name(word)

    def _name(self, name, now):
        if name not in now and name in self.unknowns:
            return self._slope_name(name, "", 0)
        return super()._name(name, now)

    def _met_below(self, end: int) -> list[tuple[int, tuple[str, str, int]]]:
        steps = self.graph.steps
        return [
            (at, self.met[steps[at][1]])
            for at in self.graph._below([end])
            if steps[at][0] == "name" and steps[at][1] in self.met
        ]

    def _slope(self, body, by, now):
        end, word = self.write(body, now), by[1]
        if word in self.unknowns:
            return self.graph.slope(end, self._slope_name(word, "", 0))
        if word not in self.columns:
            return super()._slope(body, by, now)
        g, column = self.graph, self.graph.name(word)
        for name, along in self.series.items():
            if along == word and g._known.get(("name", name)) in g._below([end]):
                raise InvalidInput(
                    f"{name} comes from a table, so its derivative in {word} is not known"
                )
        found = g.slope(end, column)
        for at, (name, letters, place) in self._met_below(end):
            whole = g.number(0)
            for letter, there in zip(self.columns, self.places[place], strict=True):
                move = g.slope(there, column)
                if g.value(move) != 0:
                    up = self._slope_name(name, letters + letter, place)
                    whole = g.operate("+", whole, g.times(up, move))
            found = g.operate("+", found, g.times(g.slope(end, at), whole))
        return found

    def _there(self, body, by, value, now):
        g, word = self.graph, by[1]
        if word not in self.columns:
            raise InvalidInput(f"at needs one of {', '.join(self.columns)}, not {word}")
        end, to = self.write(body, now), self.write(value, now)
        if self._met_below(to):
            raise InvalidInput("A place cannot depend on the unknown function")
        new = {g.name(word): to}
        for at, (name, letters, place) in self._met_below(end):
            moved = tuple(g.replaced(one, {g.name(word): to}) for one in self.places[place])
            if moved not in self.places:
                self.places.append(moved)
            new[at] = self._slope_name(name, letters, self.places.index(moved))
        return g.replaced(end, new)
