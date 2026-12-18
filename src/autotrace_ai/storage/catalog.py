"""Opening a DuckDB catalog file.

A new catalog is created with 16 KiB storage blocks instead of DuckDB's default of
256 KiB. The catalogs hold many small tables, and with the default each table and
column claims whole large blocks: a catalog of a few hundred runs would take several
megabytes, almost all of it empty. An existing catalog keeps the block size it was
created with.

The catalog is attached to an in-memory database under the name ``catalog`` and made
the default, so queries name its tables directly; temporary views live in memory.
"""

from pathlib import Path
from typing import Final

import duckdb

CATALOG_BLOCK_SIZE: Final = 16_384
"""Block size, in bytes, of a newly created catalog file."""


def _quoted(path: Path) -> str:
    return "'" + path.as_posix().replace("'", "''") + "'"


def open_catalog(path: Path, *, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Open the catalog at ``path``, creating it if needed and not ``read_only``.

    Raises:
        FileNotFoundError: If ``read_only`` and the file does not exist.
    """
    exists = path.is_file()
    if read_only and not exists:
        raise FileNotFoundError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    options = ["READ_ONLY"] if read_only else []
    if not exists:
        options.append(f"BLOCK_SIZE {CATALOG_BLOCK_SIZE}")
    connection = duckdb.connect()
    suffix = f" ({', '.join(options)})" if options else ""
    connection.execute(f"ATTACH {_quoted(path)} AS catalog{suffix}")
    connection.execute("USE catalog")
    return connection
