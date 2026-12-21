"""The exploration notebooks are committed executed, without errors, and keep labels apart.

Executing them needs the generated ``large_v1`` store, which CI does not have, so the
tests check the committed notebooks instead of running them. Re-run them with
``uv run python notebooks/run_notebooks.py``.
"""

import ast
from pathlib import Path

import nbformat
import pytest

from tests.conftest import REPO_ROOT

NOTEBOOK_DIR = REPO_ROOT / "notebooks"
NOTEBOOKS = sorted(NOTEBOOK_DIR.glob("*.ipynb"))


def test_the_three_notebooks_exist() -> None:
    assert [path.stem for path in NOTEBOOKS] == [
        "01_dataset_exploration",
        "02_failure_distribution",
        "03_feature_analysis",
    ]


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda path: path.stem)
def test_notebook_is_executed_without_errors(path: Path) -> None:
    notebook = nbformat.read(path, as_version=4)  # type: ignore[no-untyped-call]
    nbformat.validate(notebook)
    code = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert code
    counts = [cell.execution_count for cell in code]
    assert None not in counts, "run the notebook before committing it"
    assert counts == sorted(counts), "cells were run out of order"
    for cell in code:
        ast.parse(cell.source)
        for output in cell.outputs:
            assert output.output_type != "error", f"cell {cell.execution_count} failed"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda path: path.stem)
def test_notebooks_fit_preprocessing_only_through_the_development_preprocessor(
    path: Path,
) -> None:
    notebook = nbformat.read(path, as_version=4)  # type: ignore[no-untyped-call]
    source = "\n".join(cell.source for cell in notebook.cells if cell.cell_type == "code")
    # Scalers and imputers are fitted only by DevelopmentPreprocessor, on development rows.
    for forbidden in ("StandardScaler", "SimpleImputer", ".fit_transform("):
        assert forbidden not in source
