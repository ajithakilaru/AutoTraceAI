"""Execute the exploration notebooks in place, so their outputs match the current data.

Usage, from the repository root::

    uv run python notebooks/run_notebooks.py            # all notebooks
    uv run python notebooks/run_notebooks.py 01 03      # those whose names start so

The notebooks read ``data/store`` (dataset ``large_v1``) if it exists and the
committed sample otherwise. Figures for the documentation are written to
``docs/figures/eda`` only from the large dataset.
"""

import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent


def run(path: Path) -> None:
    """Execute one notebook with the repository root as working directory."""
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(
        notebook,
        timeout=1800,
        kernel_name="python3",
        resources={"metadata": {"path": str(HERE.parent)}},
    )
    client.execute()
    nbformat.write(notebook, path)


def main(prefixes: list[str]) -> None:
    """Execute every notebook, or those whose names start with one of ``prefixes``."""
    for path in sorted(HERE.glob("*.ipynb")):
        if prefixes and not any(path.name.startswith(prefix) for prefix in prefixes):
            continue
        print(f"running {path.name}", flush=True)
        run(path)


if __name__ == "__main__":
    main(sys.argv[1:])
