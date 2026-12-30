"""Learn which counterfactual test is likely to explain a failure.

The targets are results of earlier investigations: whether repairing a component removed
the failure, or whether the scenario failed with every component nominal. These are public
outcomes of simulations. No fault label is read or needed.

One logistic regression per test estimates the chance that the test is useful. Several
tests can be useful for the same failure, so the estimates need not add up to one. They
order the tests and are never evidence: only the simulated run decides a finding.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from autotrace_ai.ml.preprocessing import DevelopmentPreprocessor, grouped_folds
from autotrace_ai.schemas.diagnosis import Mechanism

PENALTIES: Final = (0.01, 0.1, 1.0, 10.0)
FOLDS: Final = 5

Scores = dict[str, dict[Mechanism, float]]
"""Estimated usefulness of each test, per failure."""


@dataclass(frozen=True)
class InterventionRanker:
    """A fitted ranker.

    Attributes:
        preprocessor: Imputation and scaling, fitted on the training failures.
        classifiers: One model per test, or the constant share of useful tests where the
            training failures hold one outcome only.
        penalty: Inverse penalty strength used.
    """

    preprocessor: DevelopmentPreprocessor
    classifiers: dict[Mechanism, LogisticRegression | float]
    penalty: float

    def scores(self, table: pd.DataFrame) -> Scores:
        """Return the estimated usefulness of every test for every row."""
        if table.empty:
            return {}
        inputs = self.preprocessor.transform(table)
        columns = {
            mechanism: (
                np.full(len(table), model)
                if isinstance(model, float)
                else model.predict_proba(inputs)[:, 1]
            )
            for mechanism, model in self.classifiers.items()
        }
        return {
            str(case_id): {m: float(values[row]) for m, values in columns.items()}
            for row, case_id in enumerate(table.index)
        }


def fit_ranker(
    table: pd.DataFrame, useful: Mapping[str, Sequence[Mechanism]], penalty: float
) -> InterventionRanker:
    """Fit a ranker on development failures.

    Args:
        table: Restricted features with ``partition`` and ``base_scenario_id``. Every row
            must be a development row.
        useful: The tests that explained each failure.
        penalty: Inverse penalty strength.

    Raises:
        ValueError: If a row is not from the development partition.
    """
    preprocessor = DevelopmentPreprocessor().fit(table)
    if len(preprocessor.fitted_run_ids) != len(table):
        raise ValueError("a ranker is trained on development failures only")
    inputs = preprocessor.transform(table)
    classifiers: dict[Mechanism, LogisticRegression | float] = {}
    for mechanism in Mechanism:
        target = np.array([mechanism in useful[str(case_id)] for case_id in table.index])
        if target.all() or not target.any():
            classifiers[mechanism] = float(target.mean())
        else:
            model = LogisticRegression(C=penalty, max_iter=10_000)
            classifiers[mechanism] = model.fit(inputs, target)
    return InterventionRanker(preprocessor, classifiers, penalty)


def out_of_fold_scores(
    table: pd.DataFrame, useful: Mapping[str, Sequence[Mechanism]], penalty: float
) -> Scores:
    """Return scores of every row by a ranker that saw none of its base scenario's rows."""
    scores: Scores = {}
    for training, held_out in grouped_folds(table, FOLDS):
        ranker = fit_ranker(table.loc[training], useful, penalty)
        scores.update(ranker.scores(table.loc[held_out]))
    return scores
