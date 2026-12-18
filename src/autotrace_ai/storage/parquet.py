"""Writing and reading Parquet files, atomically.

A file is first written next to its destination under a temporary name and then
renamed into place. A run interrupted while writing leaves at most a stray temporary
file, never a truncated Parquet file under the final name, and writing the same
content again simply replaces the file.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

COMPRESSION = "zstd"
"""Compression codec of every Parquet file in a store."""


def write_rows(path: Path, rows: Sequence[Mapping[str, Any]], schema: pa.Schema) -> int:
    """Write ``rows`` to ``path`` with ``schema`` and return the file size in bytes.

    Raises:
        pyarrow.ArrowInvalid: If a value does not fit its column type.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(list(rows), schema=schema)
    temporary = path.with_name(path.name + ".tmp")
    pq.write_table(table, temporary, compression=COMPRESSION)
    temporary.replace(path)
    return path.stat().st_size


def read_rows(path: Path) -> list[dict[str, Any]]:
    """Return every row of the Parquet file at ``path``, as dictionaries.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    if not path.is_file():
        raise FileNotFoundError(path)
    rows: list[dict[str, Any]] = pq.read_table(path).to_pylist()
    return rows


def row_count(path: Path) -> int:
    """Return the number of rows in the Parquet file at ``path``, from its footer only."""
    count: int = pq.ParquetFile(path).metadata.num_rows
    return count
