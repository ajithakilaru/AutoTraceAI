"""Preprocessing is fitted on development rows only, and folds keep base scenarios whole."""

import numpy as np
import pandas as pd
import pytest

from autotrace_ai.ml.preprocessing import (
    DevelopmentPreprocessor,
    GroupingError,
    check_grouping,
    grouped_folds,
)


def table(seed: int = 0) -> pd.DataFrame:
    """A feature table of 12 base scenarios with 4 runs each, 8/2/2 bases per partition."""
    rng = np.random.default_rng(seed)
    rows = []
    for base in range(12):
        partition = "development" if base < 8 else ("validation" if base < 10 else "evaluation")
        for run in range(4):
            rows.append(
                {
                    "run_id": f"r{base:02d}{run}",
                    "base_scenario_id": f"b{base:02d}",
                    "partition": partition,
                    "scenario_type": "cut_in",
                    "sample_count": 100,
                    "duration_s": 10.0,
                    "anchor_time_s": 2.0,
                    "x_m": rng.normal(10.0, 2.0),
                    "y_s": np.nan if run == 0 else rng.normal(1.0, 0.5),
                }
            )
    return pd.DataFrame(rows).set_index("run_id")


def test_the_preprocessor_is_fitted_on_development_rows_only() -> None:
    data = table()
    fitted = DevelopmentPreprocessor().fit(data)
    development = data[data["partition"] == "development"]
    assert set(fitted.fitted_run_ids) == set(development.index)
    assert fitted.columns == ["x_m", "y_s"]
    assert fitted.medians()["y_s"] == pytest.approx(development["y_s"].median())
    scaler = fitted.pipeline.named_steps["scale"]
    imputed_y = development["y_s"].fillna(development["y_s"].median())
    assert scaler.mean_[:2] == pytest.approx([development["x_m"].mean(), imputed_y.mean()])


def test_other_partitions_do_not_change_the_fit() -> None:
    data = table()
    changed = data.copy()
    held_out = changed["partition"] != "development"
    changed.loc[held_out, "x_m"] = 1e6
    changed.loc[held_out, "y_s"] = np.nan
    first = DevelopmentPreprocessor().fit(data)
    second = DevelopmentPreprocessor().fit(changed)
    np.testing.assert_array_equal(
        first.transform(data[~held_out]), second.transform(data[~held_out])
    )


def test_transform_adds_missingness_indicators_and_scales() -> None:
    data = table()
    fitted = DevelopmentPreprocessor().fit(data)
    assert fitted.output_names() == ["x_m", "y_s", "missing:y_s"]
    values = fitted.transform(data)
    assert values.shape == (len(data), 3)
    assert not np.isnan(values).any()
    development = values[(data["partition"] == "development").to_numpy()]
    assert development.mean(axis=0) == pytest.approx([0.0, 0.0, 0.0], abs=1e-12)


def test_fitting_needs_development_rows() -> None:
    data = table()
    with pytest.raises(ValueError, match="no development rows"):
        DevelopmentPreprocessor().fit(data[data["partition"] != "development"])


def test_a_split_base_scenario_is_rejected() -> None:
    data = table()
    data.loc["r081", "partition"] = "development"  # base b08 is otherwise validation
    with pytest.raises(GroupingError):
        check_grouping(data)
    with pytest.raises(GroupingError):
        DevelopmentPreprocessor().fit(data)


def test_grouped_folds_keep_base_scenarios_whole() -> None:
    data = table()
    folds = grouped_folds(data, n_splits=4)
    base = data["base_scenario_id"]
    held_out: list[str] = []
    for train, test in folds:
        assert not set(base[train]) & set(base[test])
        held_out += test
    development = data.index[data["partition"] == "development"]
    assert sorted(held_out) == sorted(development)


def test_too_many_folds_are_refused() -> None:
    with pytest.raises(ValueError, match="cannot fill"):
        grouped_folds(table(), n_splits=9)
