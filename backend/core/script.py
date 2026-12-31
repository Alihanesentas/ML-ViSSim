"""The language of the playground: several lines with sums, indices, cases, slopes and integrals.

    h[i] = tanh(a[i] * x + b[i])        a line for every i
    f(u) = u * exp(-u)                  a function of one's own
    sum(i, 1, 3, v[i] * h[i]) + c       the last line is the model

Everything is written out into the steps of a graph, so that a sum costs what its parts cost and
nothing below has to know what a sum is.
"""

import re

import numpy as np

from core.errors import InvalidInput
from core.expressions import CONSTANTS, OTHER_NAMES, PAIRS, Expression
from core.graph import CALLS, COMPARE, Graph

LONGEST = 4000
MOST_TERMS = 200
WORDS = {"sum", "prod", "int", "diff", "if", "at"}
RESERVED = {*CALLS, *PAIRS, *CONSTANTS, *OTHER_NAMES, *WORDS, "p", "y", "columns"}
COMPARISONS = str.maketrans({"≤": "\x01", "≥": "\x02"})
TOKEN = re.compile(
    r"\s*(?:(\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+)|([^\W\d]\w*)|(\*\*|<=|>=|[-+*/^(),\[\]<>]))"
)
LEFT = re.compile(
    r"\s*(?P<name>[^\W\d]\w*)\s*(?:\[(?P<index>[^\]]*)\]|\((?P<given>[^)]*)\))?\s*=(?!=)(?P<rest>.*)",
    re.DOTALL,
)
# Gauss–Legendre: exact for every polynomial up to the 31st power.
NODES, WEIGHTS = np.polynomial.legendre.leggauss(16)


class Line(Expression):
    """One formula of a script, read into a tree. `functions` are the names that take brackets."""

    calls = CALLS

    def __init__(self, text: str, what: str, functions=frozenset()):
        self._functions = functions
        text = text.translate(COMPARISONS).replace("\x01", "<=").replace("\x02", ">=")
        super().__init__(text, what, longest=LONGEST)

    def _split(self, text: str) -> list[tuple[str, str]]:
        tokens, at, text = [], 0, text.rstrip()
        while at < len(text):
            match = TOKEN.match(text, at)
            if not match:
                self._at = len(tokens)
                self._refuse(f"{text[at:].strip()[0]!r} is not allowed")
            number, name, sign = match.groups()
            kind = "number" if number else "name" if name else "sign"
            tokens.append((kind, number or name or ("^" if sign == "**" else sign)))
            at = match.end()
            self._ends.append(at)
        return tokens

    def _single(self):
        if self._at < len(self._tokens):
            kind, word = self._tokens[self._at]
            if kind == "name" and word in WORDS:
                self._at += 1
                return getattr(self, f"_{word}_of")()
            if kind == "name" and word in self._functions and self._sign_after("("):
                self._at += 2
                return ("apply", word, *self._list(")"))
            if kind == "name" and self._sign_after("["):
                self._at += 2
                return ("index", word, *self._list("]"))
        return super()._single()

    def _sign_after(self, sign: str) -> bool:
        return self._tokens[self._at + 1 : self._at + 2] == [("sign", sign)]

    def _list(self, end: str) -> list:
        found = [self._sum()]
        while self._next_is(","):
            self._at += 1
            found.append(self._sum())
        self._expect(end)
        return found

    def _variable(self, word: str) -> str:
        kind, name = self._tokens[self._at] if self._at < len(self._tokens) else ("", "")
        if kind != "name" or name in RESERVED:
            self._refuse(f"{word} needs a letter that counts, as in {word}(i, 1, 3, w[i])")
        self._at += 1
        return name

    def _ranged(self, word: str):
        self._expect("(")
        name = self._variable(word)
        self._expect(",")
        low = self._sum()
        self._expect(",")
        high = self._sum()
        self._expect(",")
        body = self._sum()
        self._expect(")")
        return (word, name, low, high, body)

    def _sum_of(self):
        return self._ranged("sum")

    def _prod_of(self):
        return self._ranged("prod")

    def _int_of(self):
        return self._ranged("int")

    def _diff_of(self):
        self._expect("(")
        body = self._sum()
        self._expect(",")
        if self._at >= len(self._tokens) or self._tokens[self._at][0] != "name":
            self._refuse("diff needs a name, as in diff(sin(x), x)")
        by = self._single()
        self._expect(")")
        return ("diff", body, by)

    def _at_of(self):
        self._expect("(")
        body = self._sum()
        self._expect(",")
        if self._at >= len(self._tokens) or self._tokens[self._at][0] != "name":
            self._refuse("at needs a name, as in at(diff(p, t), t, 0)")
        by = self._single()
        self._expect(",")
        value = self._sum()
        self._expect(")")
        return ("at", body, by, value)

    def _if_of(self):
        self._expect("(")
        left = self._sum()
        if not self._next_is(*COMPARE):
            self._refuse("if needs a comparison, as in if(x > 0, a, b)")
        compare, right = self._take(), self._sum()
        self._expect(",")
        then = self._sum()
        self._expect(",")
        other = self._sum()
        self._expect(")")
        return ("if", compare, left, right, then, other)


class Script:
    """Several lines. The last one is the result, and the others can be used in it."""

    def __init__(self, text: str, columns: tuple[str, ...], what: str = "model"):
        self.graph, self.columns, self.what = Graph(), columns, what
        self._lines: dict[str, tuple[str, tuple[str, ...], tuple]] = {}
        self._done: dict[tuple, int] = {}
        self._open: list[str] = []
        if len(text) > LONGEST:
            raise InvalidInput(f"The {what} is longer than {LONGEST} characters")
        lines = [line for line in re.split(r"[\n;]", text) if line.strip()]
        if not lines:
            raise InvalidInput(f"The {what} is empty")
        parts = [LEFT.fullmatch(line) for line in lines]
        self._functions = {m["name"] for m in parts if m and m["given"] is not None}
        for match in parts[:-1]:
            self._define(match, lines[parts.index(match)])
        # The last line may say `p = …`, or nothing in front.
        last, body = parts[-1], lines[-1]
        if last and (last["name"] != "p" or last["index"] is not None or last["given"] is not None):
            raise InvalidInput(f"The last line is the {what} itself, so it has to begin with p =")
        tree = self._read(last["rest"] if last else body, what)
        self.end = self.write(tree, {})
        # Lines such as u = … that stand for one thing, and the one that is the result, if any.
        self.plain = tuple(name for name, (kind, *_) in self._lines.items() if kind == "plain")
        self.shown = tree[1] if tree[0] == "name" and tree[1] in self.plain else None

    def _define(self, match, line: str):
        if not match:
            raise InvalidInput(f"Only the last line may stand alone. Give {line.strip()!r} a name.")
        name = match["name"]
        if name in RESERVED or name in self.columns or name == "x":
            raise InvalidInput(f"{name} already has a meaning, so a line cannot give it another")
        if name in self._lines:
            raise InvalidInput(f"Two lines say what {name} is")
        inside = match["index"] if match["index"] is not None else match["given"]
        names = tuple(word.strip() for word in inside.split(",")) if inside is not None else ()
        if any(not re.fullmatch(r"[^\W\d]\w*", one) or one in RESERVED for one in names):
            raise InvalidInput(f"In front of = write {name}[i] or {name}(u), with letters inside")
        kind = "index" if match["index"] is not None else "call" if names else "plain"
        self._lines[name] = (kind, names, self._read(match["rest"], f"line for {name}"))

    def _read(self, text: str, what: str) -> tuple:
        return Line(text, what, self._functions).tree

    def also(self, text: str, what: str, names: dict[str, int]) -> int:
        """Another formula that can use the lines, `names`, and p as a function of the columns."""
        before, self._functions = self._functions, {*self._functions, "p"}
        try:
            return self.write(self._read(text, what), names)
        finally:
            self._functions = before

    def terms(self, text: str, names: dict[str, int]) -> list[int]:
        """The parts that such a formula adds up, as somebody wrote it, each on its own."""
        before, self._functions = self._functions, {*self._functions, "p"}
        try:
            found, waiting = [], [self._read(text, "terms")]
            while waiting:
                node = waiting.pop()
                if node[0] in ("+", "-") and len(node) == 3:
                    waiting += node[1:]
                else:
                    found.append(self.write(node, names))
            return found
        finally:
            self._functions = before

    # ---- Writing out

    def write(self, node: tuple, now: dict[str, int]) -> int:
        """The steps of a tree. `now` holds what the letters of sums and functions stand for."""
        kind, *parts = node
        g = self.graph
        if kind == "number":
            return g.number(parts[0])
        if kind == "name":
            return self._name(parts[0], now)
        if kind == "index":
            return self._indexed(parts[0], [self._whole(one, now) for one in parts[1:]])
        if kind == "apply":
            return self._apply(parts[0], [self.write(one, now) for one in parts[1:]])
        if kind == "call":
            return g.call(parts[0], *(self.write(one, now) for one in parts[1:]))
        if kind == "if":
            return g.choose(parts[0], *(self.write(one, now) for one in parts[1:]))
        if kind in ("sum", "prod"):
            return self._repeat(kind, *parts, now)
        if kind == "int":
            return self._integral(*parts, now)
        if kind == "diff":
            return self._slope(*parts, now)
        if kind == "at":
            return self._there(*parts, now)
        return g.operate(kind, *(self.write(one, now) for one in parts))

    def _name(self, name: str, now: dict[str, int]) -> int:
        if name in now:
            return now[name]
        if name in self._lines:
            kind, _names, _tree = self._lines[name]
            if kind != "plain":
                how = f"{name}[1]" if kind == "index" else f"{name}(x)"
                raise InvalidInput(f"{name} needs something behind it, as in {how}")
            return self._use(name, ())
        if name == "columns":
            return self.graph.number(len(self.columns))
        return self.graph.name(name)

    def _use(self, name: str, given: tuple[int, ...]) -> int:
        """A line with these values for its letters."""
        _kind, names, tree = self._lines[name]
        if len(given) != len(names):
            raise InvalidInput(f"{name} takes {len(names)} values, not {len(given)}")
        if name in self._open:
            raise InvalidInput(f"The line for {name} uses itself")
        if (name, given) not in self._done:
            self._open.append(name)
            try:
                self._done[name, given] = self.write(tree, dict(zip(names, given, strict=True)))
            finally:
                self._open.pop()
        return self._done[name, given]

    def _whole(self, node: tuple, now: dict[str, int]) -> int:
        value = self.graph.value(self.write(node, now))
        if value is None or value != round(value):
            raise InvalidInput("Whole numbers belong into [ ] and to the ends of a sum")
        return int(value)

    def _indexed(self, name: str, at: list[int]) -> int:
        if name in self._lines:
            if self._lines[name][0] != "index":
                raise InvalidInput(f"{name} has no numbers in [ ]")
            return self._use(name, tuple(self.graph.number(k) for k in at))
        if name == "x":
            if len(at) != 1 or not 1 <= at[0] <= len(self.columns):
                there = f"x[1] to x[{len(self.columns)}]" if self.columns else "no column"
                raise InvalidInput(f"There is no column x[{', '.join(map(str, at))}], but {there}")
            return self.graph.name(self.columns[at[0] - 1])
        if name in RESERVED or name in self.columns:
            raise InvalidInput(f"{name} cannot have numbers in [ ]")
        if min(at) < 0:
            raise InvalidInput(f"The numbers in {name}[ ] cannot be below 0")
        # a1[2] must not become the same weight as a[12].
        between = "_" if name[-1].isdigit() else ""
        return self.graph.name(name + between + "_".join(map(str, at)))

    def _apply(self, name: str, given: list[int]) -> int:
        if name != "p":
            return self._use(name, tuple(given))
        # The model at another place: p(0) is what it says where its column is 0.
        used = [n for n in self.columns if ("name", n) in self.graph._known]
        used = [n for n in used if self.graph.name(n) in self.graph._below([self.end])]
        if len(given) != len(used):
            raise InvalidInput(f"p takes {len(used)} values here: {', '.join(used) or 'none'}")
        new = {self.graph.name(n): at for n, at in zip(used, given, strict=True)}
        return self.graph.replaced(self.end, new)

    def _repeat(self, kind: str, name: str, low, high, body, now) -> int:
        first, last = self._whole(low, now), self._whole(high, now)
        if last - first >= MOST_TERMS:
            raise InvalidInput(f"A sum can have at most {MOST_TERMS} parts")
        sign, total = ("+", 0) if kind == "sum" else ("*", 1)
        found = self.graph.number(total)
        for k in range(first, last + 1):
            part = self.write(body, now | {name: self.graph.number(k)})
            found = self.graph.operate(sign, found, part)
        return found

    def _integral(self, name: str, low, high, body, now) -> int:
        g = self.graph
        a, b = self.write(low, now), self.write(high, now)
        half = g.operate("/", g.operate("-", b, a), g.number(2))
        middle = g.operate("/", g.operate("+", a, b), g.number(2))
        total = g.number(0)
        for node, weight in zip(NODES, WEIGHTS, strict=True):
            place = g.operate("+", middle, g.operate("*", half, g.number(node)))
            part = g.operate("*", g.number(weight), self.write(body, now | {name: place}))
            total = g.operate("+", total, part)
        return g.operate("*", half, total)

    def _there(self, body, by, value, now) -> int:
        """The body with another value for one name, such as a slope at the beginning."""
        name = self.write(by, now)
        if self.graph.steps[name][0] != "name":
            raise InvalidInput("at needs a column or a weight, as in at(diff(p, t), t, 0)")
        return self.graph.replaced(self.write(body, now), {name: self.write(value, now)})

    def _slope(self, body, by, now) -> int:
        g = self.graph
        if by[0] == "name" and by[1] in now:
            # A letter of a function or an integral: first a name nobody else has, then its value.
            own = g.name(f"·{by[1]}{len(self._open)}")
            found = g.slope(self.write(body, now | {by[1]: own}), own)
            return g.replaced(found, {own: now[by[1]]})
        at = self.write(by, now)
        if g.steps[at][0] != "name":
            raise InvalidInput(
                "A derivative needs a column, a weight or the argument of a function"
            )
        return g.slope(self.write(body, now), at)
