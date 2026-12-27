"""Reads a table that somebody has saved as text (CSV)."""

import csv
import io

from core.errors import InvalidInput

LARGEST = 1e30
MAX_ROWS = 100_000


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
