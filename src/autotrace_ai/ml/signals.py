"""The public signals of one run as aligned numpy arrays, with missing values as NaN.

Feature extraction works on :class:`RunSignals`, built from the public telemetry
file of a stored run or from a :class:`~autotrace_ai.schemas.SimulationResult`. Both
carry only what an on-board logger could record: measured ego motion, the controller's
observation, its command and its reported status. Nothing here reads the ground-truth
half of a store.

Missing values:

* the observed lead distance and relative speed are NaN while no lead is detected;
* controller-status signals are NaN (and the state ``""``) for controllers that report
  no status;
* the perceived time-to-collision is NaN where the controller left it undefined.

A run that ends early (a collision) simply has fewer samples; the arrays have the
run's own length. :mod:`autotrace_ai.ml.events` aligns runs of different lengths.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import pyarrow.parquet as pq

from autotrace_ai.schemas.telemetry import SimulationResult
from autotrace_ai.storage.columns import flatten
from autotrace_ai.storage.public import PublicStore

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

PUBLIC_COLUMNS: Final = (
    "time_s",
    "ego__speed_mps",
    "ego__acceleration_mps2",
    "observation__lead_detected",
    "observation__lead_distance_m",
    "observation__lead_relative_speed_mps",
    "action__acceleration_mps2",
    "controller_status__state",
    "controller_status__aeb_active",
    "controller_status__perceived_ttc_s",
    "controller_status__estimated_lead_acceleration_mps2",
)
"""Public telemetry columns read for feature extraction. All are on the public channel."""


def _floats(values: Sequence[Any]) -> FloatArray:
    return np.array([np.nan if value is None else float(value) for value in values])


def _flags(values: Sequence[Any]) -> BoolArray:
    return np.array([bool(value) for value in values], dtype=bool)


@dataclass(frozen=True)
class RunSignals:
    """Aligned public signals of one run, one entry per control step.

    Attributes:
        run_id: Run identifier.
        time_s: Sample times, strictly increasing.
        ego_speed_mps: Measured ego speed.
        ego_acceleration_mps2: Measured ego acceleration over the preceding interval.
        lead_detected: Whether the sensor reported a lead.
        lead_distance_m: Observed gap to the lead; NaN without a lead.
        lead_relative_speed_mps: Observed lead speed minus ego speed; NaN without a lead.
        command_mps2: Commanded acceleration (the controller's final command).
        state: Controller state per step; ``""`` when the controller reports none.
        aeb_active: Whether emergency braking was commanded (False without a status).
        perceived_ttc_s: The controller's own time-to-collision; NaN where undefined.
        estimated_lead_acceleration_mps2: The controller's lead acceleration estimate.
    """

    run_id: str
    time_s: FloatArray
    ego_speed_mps: FloatArray
    ego_acceleration_mps2: FloatArray
    lead_detected: BoolArray
    lead_distance_m: FloatArray
    lead_relative_speed_mps: FloatArray
    command_mps2: FloatArray
    state: tuple[str, ...]
    aeb_active: BoolArray
    perceived_ttc_s: FloatArray
    estimated_lead_acceleration_mps2: FloatArray

    def __post_init__(self) -> None:
        n = len(self.time_s)
        if n == 0:
            raise ValueError("a run needs at least one sample")
        lengths = {
            len(self.ego_speed_mps),
            len(self.ego_acceleration_mps2),
            len(self.lead_detected),
            len(self.lead_distance_m),
            len(self.lead_relative_speed_mps),
            len(self.command_mps2),
            len(self.state),
            len(self.aeb_active),
            len(self.perceived_ttc_s),
            len(self.estimated_lead_acceleration_mps2),
        }
        if lengths != {n}:
            raise ValueError("all signals of a run must have the same length")
        if n > 1 and not bool(np.all(np.diff(self.time_s) > 0.0)):
            raise ValueError("time_s must increase strictly")

    def __len__(self) -> int:
        return len(self.time_s)

    @property
    def duration_s(self) -> float:
        """Time of the last sample."""
        return float(self.time_s[-1])

    @property
    def period_s(self) -> float:
        """Nominal sampling period: the median interval (NaN for a single sample)."""
        return float(np.median(np.diff(self.time_s))) if len(self) > 1 else float("nan")

    @classmethod
    def from_columns(cls, run_id: str, columns: Mapping[str, Sequence[Any]]) -> "RunSignals":
        """Build the signals from flat public telemetry columns (see :data:`PUBLIC_COLUMNS`).

        Raises:
            KeyError: If a required column is missing.
        """
        states = columns["controller_status__state"]
        return cls(
            run_id=run_id,
            time_s=_floats(columns["time_s"]),
            ego_speed_mps=_floats(columns["ego__speed_mps"]),
            ego_acceleration_mps2=_floats(columns["ego__acceleration_mps2"]),
            lead_detected=_flags(columns["observation__lead_detected"]),
            lead_distance_m=_floats(columns["observation__lead_distance_m"]),
            lead_relative_speed_mps=_floats(columns["observation__lead_relative_speed_mps"]),
            command_mps2=_floats(columns["action__acceleration_mps2"]),
            state=tuple("" if value is None else str(value) for value in states),
            aeb_active=_flags(columns["controller_status__aeb_active"]),
            perceived_ttc_s=_floats(columns["controller_status__perceived_ttc_s"]),
            estimated_lead_acceleration_mps2=_floats(
                columns["controller_status__estimated_lead_acceleration_mps2"]
            ),
        )


def signals_from_result(result: SimulationResult) -> RunSignals:
    """Return the signals of a public run record held in memory."""
    rows = [flatten(sample) for sample in result.samples]
    columns = {name: [row.get(name) for row in rows] for name in PUBLIC_COLUMNS}
    return RunSignals.from_columns(result.metadata.run_id, columns)


def load_signals(store: PublicStore, run_id: str) -> RunSignals:
    """Read the signals of a stored run from its public telemetry file.

    Raises:
        KeyError: If the run is not recorded or has no telemetry (a failed simulation).
    """
    files = store.telemetry_files([run_id])
    if not files:
        raise KeyError(f"run {run_id} has no public telemetry")
    table = pq.read_table(files[0], columns=list(PUBLIC_COLUMNS))
    return RunSignals.from_columns(run_id, table.to_pydict())
