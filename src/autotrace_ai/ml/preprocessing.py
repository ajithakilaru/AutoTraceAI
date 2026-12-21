"""Imputation and scaling fitted on development data only, and grouped folds.

The dataset's partitions are grouped by base scenario (see ``docs/datasets.md``): every
variant, seed and paired run of a base scenario is in the same partition. This module
keeps that grouping:

* :class:`DevelopmentPreprocessor` fits its imputer and scaler on the development rows
  of a feature table and nothing else; validation and evaluation rows are only
  transformed. There is no way to fit it on other rows.
* :func:`grouped_folds` splits the development rows into cross-validation folds by base
  scenario, so no base scenario is on both sides of a fold.
* :func:`check_grouping` verifies that a table's partitions are grouped.

Missing values are imputed with the development median, and a missingness indicator
column is added for each feature that has missing values in the development rows,
because missingness is informative here (for example "no lead was ever observed").
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Final

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from autotrace_ai.ml.pipeline import feature_columns
from autotrace_ai.schemas.dataset import PartitionName

FIT_PARTITION: Final = PartitionName.DEVELOPMENT
"""The only partition preprocessing is fitted on."""


class GroupingError(ValueError):
    """A base scenario appears in more than one partition, or a fold splits one."""


def check_grouping(table: pd.DataFrame) -> None:
    """Check that every base scenario of a feature table is in exactly one partition.

    Raises:
        GroupingError: If a base scenario is in more than one partition.
    """
    spread = table.groupby("base_scenario_id")["partition"].nunique()
    split = sorted(spread[spread > 1].index)
    if split:
        raise GroupingError(f"base scenarios in more than one partition: {split[:5]}")


def development_rows(table: pd.DataFrame) -> pd.DataFrame:
    """Return the development rows of a feature table.

    Raises:
        ValueError: If there are none.
    """
    rows = table[table["partition"] == FIT_PARTITION.value]
    if rows.empty:
        raise ValueError("the table has no development rows to fit on")
    return rows


@dataclass
class DevelopmentPreprocessor:
    """Median imputation with missingness indicators, then standard scaling.

    Attributes:
        columns: Feature columns, fixed at :meth:`fit`.
        fitted_run_ids: The development runs the preprocessing was fitted on.
    """

    columns: list[str] = field(default_factory=list)
    fitted_run_ids: tuple[str, ...] = ()
    _pipeline: Pipeline | None = field(default=None, repr=False)

    def fit(
        self, table: pd.DataFrame, columns: Sequence[str] | None = None
    ) -> "DevelopmentPreprocessor":
        """Fit on the development rows of ``table``; other rows are ignored.

        Args:
            table: A feature table with a ``partition`` column.
            columns: Feature columns to use; all feature columns if ``None``.

        Raises:
            ValueError: If the table has no development rows.
            GroupingError: If the table's partitions are not grouped.
        """
        check_grouping(table)
        rows = development_rows(table)
        self.columns = list(columns) if columns is not None else feature_columns(table)
        self._pipeline = Pipeline(
            [
                (
                    "impute",
                    SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                ),
                ("scale", StandardScaler()),
            ]
        )
        self._pipeline.fit(rows[self.columns].to_numpy(dtype=float))
        self.fitted_run_ids = tuple(str(run_id) for run_id in rows.index)
        return self

    @property
    def pipeline(self) -> Pipeline:
        """The fitted scikit-learn pipeline.

        Raises:
            RuntimeError: Before :meth:`fit`.
        """
        if self._pipeline is None:
            raise RuntimeError("fit the preprocessor first")
        return self._pipeline

    def output_names(self) -> list[str]:
        """Return the names of the transformed columns: features, then indicators."""
        imputer: SimpleImputer = self.pipeline.named_steps["impute"]
        names = list(self.columns)
        indicator = imputer.indicator_
        if indicator is not None:
            names += [f"missing:{self.columns[i]}" for i in indicator.features_]
        return names

    def transform(self, table: pd.DataFrame) -> npt.NDArray[np.float64]:
        """Impute and scale the feature columns of any rows of ``table``."""
        values: npt.NDArray[np.float64] = self.pipeline.transform(
            table[self.columns].to_numpy(dtype=float)
        )
        return values

    def medians(self) -> dict[str, float]:
        """Return the fitted imputation value of each feature."""
        imputer: SimpleImputer = self.pipeline.named_steps["impute"]
        return {
            name: float(value)
            for name, value in zip(self.columns, imputer.statistics_, strict=True)
        }


def grouped_folds(table: pd.DataFrame, n_splits: int = 5) -> list[tuple[list[str], list[str]]]:
    """Split the development rows into folds grouped by base scenario.

    Returns:
        ``(training run ids, held-out run ids)`` per fold.

    Raises:
        ValueError: If there are fewer base scenarios than folds.
    """
    rows = development_rows(table)
    groups = rows["base_scenario_id"].to_numpy()
    if len(set(groups)) < n_splits:
        raise ValueError(f"{len(set(groups))} base scenarios cannot fill {n_splits} folds")
    run_ids = [str(run_id) for run_id in rows.index]
    folds: list[tuple[list[str], list[str]]] = []
    for train, test in GroupKFold(n_splits=n_splits).split(run_ids, groups=groups):
        train_ids = [run_ids[i] for i in train]
        test_ids = [run_ids[i] for i in test]
        if set(groups[train]) & set(groups[test]):
            raise GroupingError("a fold splits a base scenario")
        folds.append((train_ids, test_ids))
    return folds
