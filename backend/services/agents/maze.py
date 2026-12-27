"""Grid worlds for the learning agent: walls, pits and a goal, made from a seed."""

from collections import deque
from dataclasses import dataclass, field
from random import Random

from core.errors import InvalidInput

FREE, WALL, GOAL, PIT, PRIZE = range(5)
SMALL = 0.25  # the small prize is this part of the large one
# Up, right, down, left. The neighbours in this list are the ways the floor can push.
WAYS = ((-1, 0), (0, 1), (1, 0), (0, -1))
KINDS = {
    "rooms": "Rooms",
    "maze": "Narrow maze",
    "field": "Stony field",
    "cliff": "Cliff walk",
    "prizes": "Two prizes",
}


@dataclass(frozen=True)
class Maze:
    """Cells are counted row by row from the top left."""

    rows: int
    columns: int
    cells: tuple[int, ...]
    start: int
    # Where one stands after going each way from each cell. A wall or the edge lets nobody through.
    targets: tuple[tuple[int, ...], ...] = field(init=False, repr=False)

    def __post_init__(self):
        targets = tuple(
            tuple(self._target(cell, way) for way in WAYS) for cell in range(len(self.cells))
        )
        object.__setattr__(self, "targets", targets)

    def _target(self, cell: int, way: tuple[int, int]) -> int:
        row, column = cell // self.columns + way[0], cell % self.columns + way[1]
        if not (0 <= row < self.rows and 0 <= column < self.columns):
            return cell
        there = row * self.columns + column
        return cell if self.cells[there] == WALL else there

    def distances(self) -> dict[int, int]:
        """The fewest moves to every cell from the start. The end of an episode is never crossed."""
        found, waiting = {self.start: 0}, deque([self.start])
        while waiting:
            cell = waiting.popleft()
            if self.cells[cell] != FREE:
                continue
            for there in self.targets[cell]:
                if there not in found:
                    found[there] = found[cell] + 1
                    waiting.append(there)
        return found

    def shortest(self) -> int | None:
        """The fewest moves from the start to the goal, or None when it is walled off."""
        return self.distances().get(self.cells.index(GOAL))


def make_maze(kind: str, size: int, pits: int, seed: int, changed: tuple[int, ...] = ()) -> Maze:
    """A maze whose goal can be reached. `changed` cells become a wall, or are freed of theirs."""
    rng = Random(seed)
    for _ in range(1000):
        rows, columns, cells = _DRAWN[kind](size, rng)
        maze = Maze(rows, columns, tuple(cells), (rows - 1) * columns)
        if maze.shortest() is not None:
            break
    else:
        raise InvalidInput("No way to the goal was found: try another seed")
    maze = _dig(maze, pits, rng)
    return _change(maze, changed) if changed else maze


def _dig(maze: Maze, pits: int, rng: Random) -> Maze:
    """Put pits at random places, but never across the last way to the goal."""
    free = [k for k, cell in enumerate(maze.cells) if cell == FREE and k != maze.start]
    for cell in rng.sample(free, len(free)):
        if not pits:
            break
        dug = _with(maze, {cell: PIT})
        if dug.shortest() is not None:
            maze, pits = dug, pits - 1
    return maze


def _change(maze: Maze, changed: tuple[int, ...]) -> Maze:
    new = {}
    for cell in changed:
        if cell >= len(maze.cells):
            raise InvalidInput(f"changed names cell {cell}, the maze has {len(maze.cells)}")
        if cell == maze.start or maze.cells[cell] in (GOAL, PRIZE):
            raise InvalidInput("The start and the goal cannot become a wall")
        new[cell] = FREE if maze.cells[cell] == WALL else WALL
    return _with(maze, new)


def _with(maze: Maze, new: dict[int, int]) -> Maze:
    cells = tuple(new.get(k, cell) for k, cell in enumerate(maze.cells))
    return Maze(maze.rows, maze.columns, cells, maze.start)


# ---- How each kind is drawn. The start is at the bottom left, the goal at the top right.


def _rooms(size: int, rng: Random):
    """Rooms of about five cells a side, with one door in every wall between two of them."""
    count = max(2, round((size + 1) / 6))
    lines = [round(k * (size + 1) / count) - 1 for k in range(count + 1)]
    cells = [FREE] * size**2
    for line in lines[1:-1]:
        for k in range(size):
            cells[line * size + k] = cells[k * size + line] = WALL
    for line in lines[1:-1]:
        for before, after in zip(lines, lines[1:], strict=False):
            cells[line * size + rng.randrange(before + 1, after)] = FREE
            cells[rng.randrange(before + 1, after) * size + line] = FREE
    cells[size - 1] = GOAL
    return size, size, cells


def _narrow(size: int, rng: Random):
    """Passages one cell wide, dug from cell to cell, with a few walls opened for second ways."""
    size -= 1 - size % 2  # passages lie on every second line
    cells = [WALL] * size**2
    cells[0], way = FREE, [(0, 0)]
    while way:
        row, column = way[-1]
        steps = [
            (row + 2 * a, column + 2 * b)
            for a, b in WAYS
            if 0 <= row + 2 * a < size and 0 <= column + 2 * b < size
        ]
        steps = [(r, c) for r, c in steps if cells[r * size + c] == WALL]
        if not steps:
            way.pop()
            continue
        r, c = rng.choice(steps)
        cells[r * size + c] = cells[(row + r) // 2 * size + (column + c) // 2] = FREE
        way.append((r, c))
    for cell in range(size**2):
        # Between two passages, one of the two numbers is odd.
        if (cell // size + cell % size) % 2 and rng.random() < 0.1:
            cells[cell] = FREE
    cells[size - 1] = GOAL
    return size, size, cells


def _field(size: int, rng: Random, stones: float = 0.2):
    cells = [WALL if rng.random() < stones else FREE for _ in range(size**2)]
    cells[size * (size - 1)] = FREE
    cells[size - 1] = GOAL
    return size, size, cells


def _cliff(size: int, rng: Random):
    """The cliff walk of Sutton and Barto: the short way leads along the edge."""
    rows = max(4, round(size / 3))
    cells = [FREE] * (rows * size)
    cells[-size + 1 :] = [PIT] * (size - 2) + [GOAL]
    return rows, size, cells


def _prizes(size: int, rng: Random):
    """A small prize close to the start and the large one far away."""
    rows, columns, cells = _field(size, rng, 0.12)
    maze = Maze(rows, columns, tuple(cells), (rows - 1) * columns)
    near = [cell for cell, moves in maze.distances().items() if moves == max(2, size // 3)]
    if near:
        cells[rng.choice(sorted(near))] = PRIZE
    return rows, columns, cells


_DRAWN = {"rooms": _rooms, "maze": _narrow, "field": _field, "cliff": _cliff, "prizes": _prizes}
