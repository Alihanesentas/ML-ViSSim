"""Reads a table that somebody has saved as text (CSV)."""

import csv
import io
from functools import lru_cache

import numpy as np

from core.errors import InvalidInput

LARGEST = 1e30
MAX_ROWS = 100_000
# What programs write into a cell without a value.
EMPTY = {"nan", "na", "n/a", "null", "none", "-"}


class Table:
    """The cells of a table as text, and the names of its columns if its first line has any."""

    def __init__(self, content: str):
        content = content.removeprefix("\ufeff")
        first_line = content.lstrip().split("\n", 1)[0]
        # Tables from countries that write 1,5 use a semicolon between the columns.
        separator = max(";\t,", key=first_line.count)
        self._comma_decimals = separator == ";"
        try:
            lines = csv.reader(io.StringIO(content), delimiter=separator)
            self.rows = [row for row in lines if any(row)]
        except csv.Error as error:
            raise InvalidInput(f"This is no CSV table: {error}") from None
        if not self.rows:
            raise InvalidInput("The file is empty")
        self.header = [cell.strip() for cell in self.rows[0]]
        self.named = any(cell and self.number(cell) is None for cell in self.header)
        if self.named:
            self.rows = self.rows[1:]
        if len(self.rows) > MAX_ROWS:
            raise InvalidInput(f"The table has more than {MAX_ROWS} rows")

    def number(self, cell: str) -> float | None:
        cell = cell.strip()
        if self._comma_decimals:
            cell = cell.replace(",", ".")
        try:
            value = float(cell)
        except ValueError:
            return None
        return value if abs(value) < LARGEST else None


@lru_cache(maxsize=4)
def number_columns(content: str, most: int) -> tuple[tuple[str, np.ndarray], ...]:
    """Every column with numbers, by its own name. An empty cell is no number."""
    table = Table(content)
    width = max((len(row) for row in table.rows), default=0)
    rows = [[*row, *[""] * (width - len(row))] for row in table.rows]
    if not 5 <= len(rows) <= most:
        raise InvalidInput(f"The table has {len(rows)} rows. It needs 5 to {most}.")
    found = []
    for k in range(width):
        cells = ["" if row[k].strip().lower() in EMPTY else row[k].strip() for row in rows]
        numbers = [table.number(cell) for cell in cells]
        # A word in a column makes it a column of words.
        if any(n is None and cell for n, cell in zip(numbers, cells, strict=True)):
            continue
        values = np.array([np.nan if n is None else n for n in numbers], dtype=float)
        if np.isfinite(values).any():
            named = table.named and k < len(table.header) and table.header[k].strip()
            found.append((named or f"Column {k + 1}", values))
    if len(found) < 2:
        raise InvalidInput("The table needs at least two columns with numbers")
    return tuple(found)
