"""Analysis tables of a stored dataset for exploration notebooks: public data with labels.

:func:`run_overview` joins, per run, the public record (scenario type, verdict, trace
length, partition, sampled scenario parameters) with the ground truth (role, fault type
and severity, the oracle's safety metrics). :func:`pair_overview` puts each nominal run
next to its faulty partner.

These tables carry fault labels and true metrics, so they are ground truth: they serve
exploratory analysis and, later, offline scoring after a diagnosis has been made. They
must never be joined onto a feature table that a blind model is trained on; the feature
tables of :mod:`autotrace_ai.ml` are built without them.
"""

import json
from pathlib import Path
from typing import Final

import duckdb
import pandas as pd

from autotrace_ai.storage.layout import StoreLayout

FAULT_SEVERITY_UNIT: Final = {
    "braking_response_delay": "s",
    "distance_observation_bias": "m",
    "relative_velocity_observation_delay": "s",
}
"""Unit of the ``severity`` column for each fault type."""

_RUNS_SQL: Final = """
SELECT
    d.run_id,
    d.base_scenario_id,
    d.partition,
    r.scenario_type,
    r.execution_status,
    r.verdict,
    r.termination_reason,
    r.sample_count,
    r.collision_time_s,
    b.parameters_json,
    p.variant_index,
    p.role,
    l.fault_type,
    l.fault_code,
    COALESCE(l.delay_s, l.bias_m) AS severity,
    l.activation_time_s AS fault_activation_time_s,
    e.collision,
    e.min_time_to_collision_s,
    e.min_distance_m,
    e.min_time_headway_s,
    e.time_below_critical_ttc_s,
    e.max_brake_response_time_s,
    e.max_deceleration_mps2,
    e.max_jerk_mps3,
    e.invalid_reasons,
    s.failure_mode
FROM pub.dataset_runs d
JOIN pub.runs r USING (run_id)
JOIN pub.base_scenarios b ON b.base_scenario_id = d.base_scenario_id
LEFT JOIN pub.failure_signatures s USING (run_id)
JOIN gt.plan p ON p.dataset = d.dataset AND p.run_id = d.run_id
LEFT JOIN gt.labels l ON l.run_id = d.run_id
LEFT JOIN gt.evaluations e ON e.run_id = d.run_id
WHERE d.dataset = ?
ORDER BY d.run_id
"""


def _connect(root: Path) -> duckdb.DuckDBPyConnection:
    layout = StoreLayout(root)
    for path in (layout.public_catalog, layout.private_catalog):
        if not path.is_file():
            raise FileNotFoundError(path)
    con = duckdb.connect()
    con.execute(f"ATTACH '{layout.public_catalog.as_posix()}' AS pub (READ_ONLY)")
    con.execute(f"ATTACH '{layout.private_catalog.as_posix()}' AS gt (READ_ONLY)")
    return con


def run_overview(root: Path, dataset: str) -> pd.DataFrame:
    """Return one row per run of ``dataset`` with public data, labels and safety metrics.

    The sampled base-scenario parameters become ``param:<name>`` columns. ``fault_type``
    is ``nominal`` for nominal runs; ``severity`` is the delay (s) or bias (m).

    Raises:
        FileNotFoundError: If a catalog is missing.
        KeyError: If the dataset has no runs.
    """
    con = _connect(root)
    try:
        table = con.execute(_RUNS_SQL, [dataset]).df()
    finally:
        con.close()
    if table.empty:
        raise KeyError(f"dataset {dataset!r} has no runs in the store")
    parameters = pd.DataFrame(
        [json.loads(text) for text in table.pop("parameters_json")], index=table.index
    ).add_prefix("param:")
    table = pd.concat([table, parameters], axis=1).set_index("run_id")
    table["fault_type"] = table["fault_type"].fillna("nominal")
    return table


def pair_overview(root: Path, dataset: str) -> pd.DataFrame:
    """Return one row per nominal/faulty pair with both verdicts and key safety metrics.

    Raises:
        FileNotFoundError: If a catalog is missing.
    """
    runs = run_overview(root, dataset)
    con = _connect(root)
    try:
        pairs = con.execute(
            "SELECT pair_index, nominal_run_id, faulty_run_id FROM gt.pairs WHERE dataset = ? "
            "ORDER BY pair_index",
            [dataset],
        ).df()
    finally:
        con.close()
    keep = ["verdict", "collision", "min_time_to_collision_s", "min_distance_m"]
    nominal = runs[keep].add_prefix("nominal_")
    faulty = runs[[*keep, "fault_type", "severity", "scenario_type", "partition"]].add_prefix(
        "faulty_"
    )
    return pairs.join(nominal, on="nominal_run_id").join(faulty, on="faulty_run_id")
