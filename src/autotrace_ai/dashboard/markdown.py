"""Reading the tables of a generated Markdown report, for charts and JSON export."""

import re
from dataclasses import dataclass

_INTERVAL = re.compile(r"^(-?[\d.]+)%? to (-?[\d.]+)%?$")
_NUMBER = re.compile(r"^(-?[\d.]+)%?$")


@dataclass(frozen=True)
class Table:
    """A table and the heading it stands under. Cells are kept as written."""

    section: str
    columns: list[str]
    rows: list[list[str]]


def _cells(line: str) -> list[str]:
    return [cell.strip().strip("`") for cell in line.strip().strip("|").split("|")]


def tables(text: str) -> list[Table]:
    """Return every table of a Markdown text."""
    found: list[Table] = []
    section = ""
    lines = text.splitlines()
    for number, line in enumerate(lines):
        if line.startswith("#"):
            section = line.lstrip("#").strip()
        following = lines[number + 1] if number + 1 < len(lines) else ""
        if line.startswith("|") and re.fullmatch(r"\|[\s:|-]+\|", following):
            rows = []
            for row in lines[number + 2 :]:
                if not row.startswith("|"):
                    break
                rows.append(_cells(row))
            found.append(Table(section, _cells(line), rows))
    return found


def intervals(
    table: Table, column: str
) -> tuple[list[str], list[float], list[tuple[float, float]]] | None:
    """Return labels, values and 95% intervals of a results table.

    Args:
        table: The table.
        column: Column with the value; the interval is in ``95% interval``.

    Returns:
        ``None`` if the table has no such column or an entry cannot be read.
    """
    if column not in table.columns or "95% interval" not in table.columns:
        return None
    value_at, interval_at = table.columns.index(column), table.columns.index("95% interval")
    # Everything before the first number names the row.
    first_number = next(
        (i for i, cell in enumerate(table.rows[0]) if _NUMBER.match(cell)), value_at
    )
    labels, values, ranges = [], [], []
    for row in table.rows:
        value, interval = _NUMBER.match(row[value_at]), _INTERVAL.match(row[interval_at])
        if value is None or interval is None:
            return None
        labels.append(", ".join(row[:first_number]))
        values.append(float(value[1]))
        ranges.append((float(interval[1]), float(interval[2])))
    return labels, values, ranges
