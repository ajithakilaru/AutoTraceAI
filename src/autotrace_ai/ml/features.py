"""Interpretable run features: their registry and the restricted (controller-accessible) set.

Every feature is described by a :class:`FeatureSpec` in :data:`FEATURES`: name, unit,
definition, interpretation, the feature set it belongs to, and whether it is available
outside simulation. ``docs/feature_catalog.md`` is generated from this registry
(``uv run python -m autotrace_ai.ml.catalog``) and a test keeps the two in step.

Two feature sets:

* **restricted**: computed here from the public telemetry only, that is, from signals
  the controller or an on-board logger has (measured ego motion, the observation, the
  command, the controller status) plus the public scenario script for event-aligned
  features. This is the input of blind diagnosis.
* **assisted**: computed by :mod:`autotrace_ai.ml.assisted` from the true kinematics of
  the simulator. Simulation only; an upper-bound reference, never a diagnostic input.

No feature is computed from fault labels, injected fault values, repair settings or
any outcome label (verdict, failure signature). A test checks the names.

Undefined values (for example a time-to-collision in a run that never closes on a
lead) are NaN. Imputation is left to :mod:`autotrace_ai.ml.preprocessing`, fitted on
development data only.
"""

from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Literal

import numpy as np
from pydantic import Field

from autotrace_ai.ml.events import AnchorEvent
from autotrace_ai.ml.signals import BoolArray, FloatArray, RunSignals
from autotrace_ai.schemas.base import StrictModel
from autotrace_ai.schemas.safety import SafetyEvaluationConfig
from autotrace_ai.schemas.telemetry import ControllerState


class FeatureSet(StrEnum):
    """Which data a feature may be computed from."""

    RESTRICTED = "restricted"
    """Controller-accessible signals and the public scenario script."""
    ASSISTED = "assisted"
    """Also the simulator's true kinematics; simulation only."""


class Availability(StrEnum):
    """Where a feature could be computed outside this simulator."""

    ON_VEHICLE = "on_vehicle"
    """From an ordinary on-board log: ego motion, sensor output, commands, controller log."""
    SCRIPTED_SCENARIO = "scripted_scenario"
    """Also needs the scripted event times: simulation or a proving-ground test."""
    SIMULATION_ONLY = "simulation_only"
    """Needs the true state of every vehicle, which only a simulator provides."""


class FeatureConfig(StrictModel):
    """Settings of the feature extraction. Part of the feature specification hash.

    The thresholds below are project-specific research assumptions, chosen for the
    sample scenarios; they are documented in ``docs/features.md``.
    """

    schema_version: Literal[1] = Field(default=1, description="Schema version.")
    safety: SafetyEvaluationConfig = Field(
        default_factory=SafetyEvaluationConfig,
        description="Oracle settings whose time-to-collision, headway and critical-TTC "
        "definitions the safety-surrogate features reuse.",
    )
    brake_threshold_mps2: float = Field(
        default=1.0,
        gt=0.0,
        le=12.0,
        description="A command or measured deceleration at least this strong, as a "
        "magnitude, counts as braking.",
    )
    moving_speed_mps: float = Field(
        default=0.5,
        ge=0.0,
        le=10.0,
        description="The command residual is evaluated only while the ego is at least this "
        "fast, because a standing vehicle cannot follow a braking command.",
    )
    max_lag_s: float = Field(
        default=2.5,
        gt=0.0,
        le=10.0,
        description="Longest lag searched when estimating the relative-speed lag.",
    )
    min_lag_pairs: int = Field(
        default=20,
        ge=5,
        le=1000,
        description="Fewest aligned sample pairs the lag estimate needs at every lag.",
    )
    min_rate_std_mps: float = Field(
        default=0.2,
        ge=0.0,
        le=10.0,
        description="The lag is not estimated if the distance rate varies less than this "
        "(standard deviation): without dynamics any lag fits.",
    )
    window_before_s: float = Field(
        default=2.0, ge=0.0, le=20.0, description="Event window length before the anchor."
    )
    window_after_s: float = Field(
        default=6.0, gt=0.0, le=30.0, description="Event window length after the anchor."
    )


@dataclass(frozen=True)
class FeatureSpec:
    """Documentation of one feature.

    Attributes:
        name: Column name; ends in its unit suffix.
        unit: Unit symbol, ``1`` for counts and fractions.
        feature_set: Feature set the feature belongs to.
        availability: Where it could be computed outside this simulator.
        family: Group of related features.
        definition: How it is computed.
        interpretation: What it tells an analyst.
        missing: When it is NaN.
    """

    name: str
    unit: str
    feature_set: FeatureSet
    availability: Availability
    family: str
    definition: str
    interpretation: str
    missing: str


R, A = FeatureSet.RESTRICTED, FeatureSet.ASSISTED
VEHICLE, SCRIPTED, SIM = (
    Availability.ON_VEHICLE,
    Availability.SCRIPTED_SCENARIO,
    Availability.SIMULATION_ONLY,
)
NEVER: Final = "never"
NO_LEAD: Final = "the sensor never reported a lead"

FEATURES: Final[tuple[FeatureSpec, ...]] = (
    # Safety surrogates from the observation.
    FeatureSpec(
        "obs_min_ttc_s",
        "s",
        R,
        VEHICLE,
        "safety surrogate (observed)",
        "Minimum of observed gap / closing speed over samples where the observed closing "
        "speed exceeds the oracle's minimum closing speed; 0 at an observed gap of 0.",
        "How close to a collision the controller believed it was. Differs from the true "
        "minimum TTC when the observation is wrong.",
        "the ego never closed on an observed lead",
    ),
    FeatureSpec(
        "obs_min_distance_m",
        "m",
        R,
        VEHICLE,
        "safety surrogate (observed)",
        "Minimum observed gap to the lead.",
        "Smallest perceived clearance.",
        NO_LEAD,
    ),
    FeatureSpec(
        "obs_min_time_headway_s",
        "s",
        R,
        VEHICLE,
        "safety surrogate (observed)",
        "Minimum of observed gap / measured ego speed while the ego drives at least the "
        "oracle's headway minimum speed.",
        "Tightest perceived following time.",
        "no lead was observed while the ego was moving",
    ),
    FeatureSpec(
        "obs_critical_ttc_duration_s",
        "s",
        R,
        VEHICLE,
        "safety surrogate (observed)",
        "Total time with an observed time-to-collision below the oracle's critical TTC "
        "(each sample counts until the next).",
        "Exposure to perceived critical situations.",
        NEVER,
    ),
    # Ego kinematics.
    FeatureSpec(
        "ego_speed_mean_mps",
        "m/s",
        R,
        VEHICLE,
        "ego kinematics",
        "Mean measured ego speed over the run.",
        "Overall pace of the run.",
        NEVER,
    ),
    FeatureSpec(
        "ego_speed_std_mps",
        "m/s",
        R,
        VEHICLE,
        "ego kinematics",
        "Standard deviation of the measured ego speed.",
        "Speed variation: large in stop-and-go and in hard braking.",
        NEVER,
    ),
    FeatureSpec(
        "ego_speed_drop_mps",
        "m/s",
        R,
        VEHICLE,
        "ego kinematics",
        "Largest drop of the measured speed below its running maximum.",
        "Deepest slowdown of the run.",
        NEVER,
    ),
    FeatureSpec(
        "ego_max_deceleration_mps2",
        "m/s²",
        R,
        VEHICLE,
        "ego kinematics",
        "Largest measured deceleration, as a magnitude (0 if the ego never braked).",
        "Hardest braking.",
        NEVER,
    ),
    FeatureSpec(
        "jerk_rms_mps3",
        "m/s³",
        R,
        VEHICLE,
        "ego kinematics",
        "Root mean square of the measured jerk, with the oracle's jerk definition.",
        "Overall harshness of the longitudinal control.",
        "the run has fewer than 3 samples",
    ),
    FeatureSpec(
        "jerk_max_abs_mps3",
        "m/s³",
        R,
        VEHICLE,
        "ego kinematics",
        "Largest magnitude of the measured jerk.",
        "Single harshest change of acceleration (AEB onset, brake release).",
        "the run has fewer than 3 samples",
    ),
    FeatureSpec(
        "jerk_p95_abs_mps3",
        "m/s³",
        R,
        VEHICLE,
        "ego kinematics",
        "95th percentile of the jerk magnitude.",
        "Harshness without the single largest spike.",
        "the run has fewer than 3 samples",
    ),
    # Observation consistency.
    FeatureSpec(
        "distance_rate_residual_rms_mps",
        "m/s",
        R,
        VEHICLE,
        "observation consistency",
        "RMS of r_k = (d_k - d_{k-1}) / (t_k - t_{k-1}) - (v_k + v_{k-1}) / 2 over steps "
        "with a lead at both samples: the observed gap should change at the observed "
        "relative speed.",
        "Disagreement between the two observed lead signals. Near 0.1 m/s in nominal "
        "runs; larger when one of them is delayed or jumps. A new lead (cut-in) also "
        "causes one large step.",
        "fewer than two consecutive samples with a lead",
    ),
    FeatureSpec(
        "distance_rate_residual_max_abs_mps",
        "m/s",
        R,
        VEHICLE,
        "observation consistency",
        "Largest |r_k|.",
        "A single jump of the observed gap (bias onset, lead change) gives a large value.",
        "fewer than two consecutive samples with a lead",
    ),
    FeatureSpec(
        "distance_rate_residual_median_abs_mps",
        "m/s",
        R,
        VEHICLE,
        "observation consistency",
        "Median |r_k|.",
        "Sustained disagreement, insensitive to single jumps: a delayed relative speed "
        "raises it, a constant distance bias does not.",
        "fewer than two consecutive samples with a lead",
    ),
    FeatureSpec(
        "relative_speed_lag_s",
        "s",
        R,
        VEHICLE,
        "observation consistency",
        "Lag L in [0, max_lag_s] minimising the median |(v_k + v_{k-1}) / 2 - rate_{k-L}|, "
        "where rate is the observed gap's rate of change.",
        "Estimated delay of the observed relative speed behind the observed gap. About 0 "
        "in nominal runs.",
        "too few lead samples, or the gap rate hardly varies",
    ),
    FeatureSpec(
        "lead_detected_fraction",
        "1",
        R,
        VEHICLE,
        "observation consistency",
        "Fraction of samples with a detected lead.",
        "How much of the run had a vehicle ahead in the ego's lane.",
        NEVER,
    ),
    FeatureSpec(
        "lead_dropout_count",
        "1",
        R,
        VEHICLE,
        "observation consistency",
        "Number of transitions from a detected lead to none.",
        "Lead losses: lane changes of the lead, or a lead leaving the sensor range.",
        NEVER,
    ),
    FeatureSpec(
        "estimated_lead_acceleration_max_abs_mps2",
        "m/s²",
        R,
        VEHICLE,
        "observation consistency",
        "Largest magnitude of the controller's own lead acceleration estimate.",
        "Spikes when the observed lead signals jump; real leads brake at most 9 m/s².",
        "no status reported, or no lead",
    ),
    # Actuation.
    FeatureSpec(
        "command_residual_rms_mps2",
        "m/s²",
        R,
        VEHICLE,
        "actuation",
        "RMS of e_k = a_k - u_{k-1} (measured acceleration minus the previous command) "
        "over steps where the ego moves at both samples.",
        "How well the vehicle follows its commands. Limits and an actuation delay raise it.",
        "the ego never moved for two consecutive samples",
    ),
    FeatureSpec(
        "command_residual_max_abs_mps2",
        "m/s²",
        R,
        VEHICLE,
        "actuation",
        "Largest |e_k| over the same steps.",
        "Worst single mismatch between command and response.",
        "the ego never moved for two consecutive samples",
    ),
    FeatureSpec(
        "brake_command_residual_rms_mps2",
        "m/s²",
        R,
        VEHICLE,
        "actuation",
        "RMS of e_k over moving steps whose previous command is a braking command "
        "(u_{k-1} <= -brake_threshold).",
        "Response to braking commands only: a delayed brake leaves the vehicle coasting.",
        "no braking command while moving",
    ),
    FeatureSpec(
        "brake_response_delay_s",
        "s",
        R,
        VEHICLE,
        "actuation",
        "Longest time from a braking-command onset (moving, command crosses "
        "-brake_threshold) to the first later sample with measured acceleration <= "
        "-brake_threshold. A response cut off by the end of the run counts up to the end.",
        "Command-to-deceleration latency: one control period in nominal runs, longer "
        "with a delayed brake.",
        "no braking-command onset while moving",
    ),
    FeatureSpec(
        "brake_response_censored_count",
        "1",
        R,
        VEHICLE,
        "actuation",
        "Number of braking-command onsets with no response before the run ended.",
        "Usually 0; 1 when the run ended (often in a collision) before the brake acted.",
        NEVER,
    ),
    # Controller behaviour.
    FeatureSpec(
        "state_transition_count",
        "1",
        R,
        VEHICLE,
        "controller behaviour",
        "Number of controller state changes.",
        "How often the controller switched mode; chatter shows as many transitions.",
        "the controller reports no status",
    ),
    FeatureSpec(
        "aeb_activation_count",
        "1",
        R,
        VEHICLE,
        "controller behaviour",
        "Number of times emergency braking became active.",
        "Repeated AEB activations suggest oscillating perceived risk.",
        "the controller reports no status",
    ),
    FeatureSpec(
        "aeb_active_duration_s",
        "s",
        R,
        VEHICLE,
        "controller behaviour",
        "Total time with emergency braking active (each sample counts until the next).",
        "Length of emergency interventions.",
        "the controller reports no status",
    ),
    FeatureSpec(
        "following_fraction",
        "1",
        R,
        VEHICLE,
        "controller behaviour",
        "Fraction of samples in the following state.",
        "Share of the run spent following a lead.",
        "the controller reports no status",
    ),
    FeatureSpec(
        "standstill_duration_s",
        "s",
        R,
        VEHICLE,
        "controller behaviour",
        "Total time in the stopped state.",
        "Time held at a standstill.",
        "the controller reports no status",
    ),
    # Event-aligned features.
    FeatureSpec(
        "event_brake_command_onset_s",
        "s",
        R,
        SCRIPTED,
        "event-aligned",
        "Time from the anchor event to the first command <= -brake_threshold at or after "
        "it, within the window.",
        "Controller reaction time to the scenario's key event.",
        "no anchor event, or no braking command in the window",
    ),
    FeatureSpec(
        "event_deceleration_onset_s",
        "s",
        R,
        SCRIPTED,
        "event-aligned",
        "Time from the anchor event to the first measured acceleration <= "
        "-brake_threshold at or after it, within the window.",
        "Vehicle reaction time to the key event: command onset plus actuation latency.",
        "no anchor event, or no braking in the window",
    ),
    FeatureSpec(
        "event_min_obs_ttc_s",
        "s",
        R,
        SCRIPTED,
        "event-aligned",
        "obs_min_ttc_s restricted to the event window.",
        "Perceived criticality of the key event itself.",
        "no anchor event, or no closing lead in the window",
    ),
    FeatureSpec(
        "event_speed_drop_mps",
        "m/s",
        R,
        SCRIPTED,
        "event-aligned",
        "Measured speed at the anchor minus the lowest measured speed after it, within the window.",
        "How much speed the ego shed in answer to the event.",
        "no anchor event, or no sample at the anchor",
    ),
    FeatureSpec(
        "event_max_deceleration_mps2",
        "m/s²",
        R,
        SCRIPTED,
        "event-aligned",
        "Largest measured deceleration after the anchor, within the window.",
        "Braking effort in answer to the event.",
        "no anchor event, or no sample after it",
    ),
    # Simulator-assisted features (autotrace_ai.ml.assisted).
    FeatureSpec(
        "true_min_ttc_s",
        "s",
        A,
        SIM,
        "safety (true)",
        "The oracle's minimum time-to-collision, from true kinematics.",
        "Actual closeness to a collision; equals the stored safety metric.",
        "the ego never closed on a vehicle in its path",
    ),
    FeatureSpec(
        "true_min_clearance_m",
        "m",
        A,
        SIM,
        "safety (true)",
        "The oracle's minimum bumper-to-bumper clearance to the target.",
        "Actual smallest gap; negative or 0 in a collision.",
        "no vehicle was ever in the ego's path",
    ),
    FeatureSpec(
        "true_min_time_headway_s",
        "s",
        A,
        SIM,
        "safety (true)",
        "The oracle's minimum time headway.",
        "Actual tightest following time.",
        "no vehicle in the path while the ego was moving",
    ),
    FeatureSpec(
        "true_critical_ttc_duration_s",
        "s",
        A,
        SIM,
        "safety (true)",
        "The oracle's time below the critical TTC.",
        "Actual exposure to critical situations.",
        NEVER,
    ),
    FeatureSpec(
        "distance_observation_residual_mean_m",
        "m",
        A,
        SIM,
        "observation error (true)",
        "Mean of observed gap minus true clearance, over samples with both an observed "
        "lead and a true target.",
        "Systematic distance error of the sensor. Close to an injected distance bias: an "
        "upper-bound reference, not a diagnostic input.",
        "no sample with both a lead and a target",
    ),
    FeatureSpec(
        "distance_observation_residual_std_m",
        "m",
        A,
        SIM,
        "observation error (true)",
        "Standard deviation of the same residual.",
        "Changing distance error: activation of a bias, lead and target disagreeing "
        "during lane changes.",
        "no sample with both a lead and a target",
    ),
    FeatureSpec(
        "distance_observation_residual_max_abs_m",
        "m",
        A,
        SIM,
        "observation error (true)",
        "Largest magnitude of the same residual.",
        "Worst distance error.",
        "no sample with both a lead and a target",
    ),
    FeatureSpec(
        "relative_velocity_residual_rms_mps",
        "m/s",
        A,
        SIM,
        "observation error (true)",
        "RMS of observed minus true relative velocity, over samples with both.",
        "Relative-speed error; a delayed reading raises it whenever the speed changes.",
        "no sample with both a lead and a target",
    ),
    FeatureSpec(
        "relative_velocity_residual_max_abs_mps",
        "m/s",
        A,
        SIM,
        "observation error (true)",
        "Largest magnitude of the same residual.",
        "Worst relative-speed error.",
        "no sample with both a lead and a target",
    ),
    FeatureSpec(
        "true_brake_response_time_s",
        "s",
        A,
        SIM,
        "actuation (true)",
        "The oracle's longest brake response time: from a true braking stimulus (target "
        "braking, or a new closing target) to the ego's deceleration; a lower bound if the "
        "run ended first.",
        "Whole-chain reaction time: perception, decision and actuation.",
        "no braking stimulus",
    ),
    FeatureSpec(
        "target_max_deceleration_mps2",
        "m/s²",
        A,
        SIM,
        "scenario severity (true)",
        "Largest true deceleration of the ego's target, as a magnitude.",
        "How hard the vehicle ahead braked: a physical input of the scenario.",
        "no vehicle was ever in the ego's path",
    ),
    FeatureSpec(
        "true_max_closing_speed_mps",
        "m/s",
        A,
        SIM,
        "scenario severity (true)",
        "Largest true closing speed (ego speed minus target speed).",
        "How fast the ego approached its target at worst.",
        "no vehicle was ever in the ego's path",
    ),
)
"""Every feature of both sets, in column order."""


def feature_names(feature_set: FeatureSet) -> tuple[str, ...]:
    """Return the names of a feature set's features, in column order."""
    return tuple(spec.name for spec in FEATURES if spec.feature_set is feature_set)


def spec_of(name: str) -> FeatureSpec:
    """Return the specification of a feature.

    Raises:
        KeyError: If there is no such feature.
    """
    for spec in FEATURES:
        if spec.name == name:
            return spec
    raise KeyError(name)


# Shared numerical helpers. Each returns NaN for an empty selection.

NAN: Final = float("nan")


def _min(values: FloatArray) -> float:
    finite = values[np.isfinite(values)]
    return float(finite.min()) if finite.size else NAN


def _max(values: FloatArray) -> float:
    finite = values[np.isfinite(values)]
    return float(finite.max()) if finite.size else NAN


def _rms(values: FloatArray) -> float:
    finite = values[np.isfinite(values)]
    return float(np.sqrt(np.mean(finite**2))) if finite.size else NAN


def _median_abs(values: FloatArray) -> float:
    finite = values[np.isfinite(values)]
    return float(np.median(np.abs(finite))) if finite.size else NAN


def _percentile_abs(values: FloatArray, q: float) -> float:
    finite = values[np.isfinite(values)]
    return float(np.percentile(np.abs(finite), q)) if finite.size else NAN


def interval_durations(time_s: FloatArray) -> FloatArray:
    """Return how long each sample's condition lasts: until the next sample, 0 for the last."""
    return np.append(np.diff(time_s), 0.0)


def time_to_collision(
    gap_m: FloatArray, relative_speed_mps: FloatArray, min_closing_speed_mps: float
) -> FloatArray:
    """Return the time-to-collision per sample with the oracle's definition; NaN if undefined.

    ``relative_speed_mps`` is the lead speed minus the ego speed (negative while closing).
    """
    closing = -relative_speed_mps
    with np.errstate(divide="ignore", invalid="ignore"):
        ttc = np.where(closing > min_closing_speed_mps, gap_m / closing, np.nan)
    return np.where(np.isfinite(gap_m) & (gap_m <= 0.0), 0.0, ttc)


def jerk(time_s: FloatArray, acceleration_mps2: FloatArray) -> FloatArray:
    """Return the jerk per sample with the oracle's definition; NaN for the first two."""
    values = np.full(len(time_s), np.nan)
    if len(time_s) >= 3:
        spacing = (time_s[2:] - time_s[:-2]) / 2.0
        values[2:] = (acceleration_mps2[2:] - acceleration_mps2[1:-1]) / spacing
    return values


def critical_duration(ttc_s: FloatArray, time_s: FloatArray, critical_ttc_s: float) -> float:
    """Return the total time with a defined time-to-collision below ``critical_ttc_s``."""
    below = np.isfinite(ttc_s) & (ttc_s < critical_ttc_s)
    return float(np.sum(interval_durations(time_s)[below]))


def _count_rising(flags: BoolArray) -> int:
    """Return how often ``flags`` turns from False to True (a True first sample counts)."""
    if flags.size == 0:
        return 0
    return int(flags[0]) + int(np.sum(flags[1:] & ~flags[:-1]))


def distance_rate(signals: RunSignals) -> tuple[FloatArray, FloatArray]:
    """Return the observed gap rate and the mean observed relative speed per interval.

    Entry ``k`` (``k >= 1``) covers the interval from sample ``k-1`` to ``k``; entry 0
    and intervals without a lead at both ends are NaN.
    """
    n = len(signals)
    rate = np.full(n, np.nan)
    mean_speed = np.full(n, np.nan)
    if n >= 2:
        both = signals.lead_detected[1:] & signals.lead_detected[:-1]
        dt = np.diff(signals.time_s)
        d = signals.lead_distance_m
        v = signals.lead_relative_speed_mps
        rate[1:] = np.where(both, np.diff(d) / dt, np.nan)
        mean_speed[1:] = np.where(both, (v[1:] + v[:-1]) / 2.0, np.nan)
    return rate, mean_speed


def relative_speed_lag(
    rate: FloatArray, mean_speed: FloatArray, period_s: float, config: FeatureConfig
) -> float:
    """Estimate by how many seconds the observed relative speed lags the observed gap rate.

    For each lag ``L`` steps, the error is the median ``|mean_speed[k] - rate[k-L]|``
    over intervals where both are defined. The lag with the smallest error wins (the
    shortest on ties). NaN if any lag has fewer than ``min_lag_pairs`` pairs or the rate
    varies too little to identify a lag.
    """
    finite_rate = rate[np.isfinite(rate)]
    if not np.isfinite(period_s) or finite_rate.size < config.min_lag_pairs:
        return NAN
    if float(np.std(finite_rate)) < config.min_rate_std_mps:
        return NAN
    max_steps = round(config.max_lag_s / period_s)
    errors: list[float] = []
    for lag in range(max_steps + 1):
        later = mean_speed[lag:]
        earlier = rate[: len(rate) - lag]
        valid = np.isfinite(later) & np.isfinite(earlier)
        if int(np.sum(valid)) < config.min_lag_pairs:
            return NAN if lag == 0 else float(np.argmin(errors) * period_s)
        errors.append(float(np.median(np.abs(later[valid] - earlier[valid]))))
    return float(np.argmin(errors) * period_s)


def command_residual(signals: RunSignals, config: FeatureConfig) -> tuple[FloatArray, BoolArray]:
    """Return ``e_k = a_k - u_{k-1}`` and whether step ``k`` moves at both samples.

    Entry 0 is NaN and never moving.
    """
    n = len(signals)
    residual = np.full(n, np.nan)
    moving = np.zeros(n, dtype=bool)
    if n >= 2:
        residual[1:] = signals.ego_acceleration_mps2[1:] - signals.command_mps2[:-1]
        speed = signals.ego_speed_mps
        moving[1:] = (speed[1:] >= config.moving_speed_mps) & (
            speed[:-1] >= config.moving_speed_mps
        )
    return residual, moving


def brake_responses(signals: RunSignals, config: FeatureConfig) -> list[tuple[float, bool]]:
    """Return ``(delay_s, censored)`` for every braking-command onset while moving.

    An onset is a sample whose command is at or below ``-brake_threshold`` while the
    previous one was not, with the ego moving. The response is the first later sample
    whose measured acceleration is at or below ``-brake_threshold``. While an onset
    waits for its response, later onsets are not counted separately.
    """
    threshold = -config.brake_threshold_mps2
    braking = signals.command_mps2 <= threshold
    decelerating = signals.ego_acceleration_mps2 <= threshold
    moving = signals.ego_speed_mps >= config.moving_speed_mps
    responses: list[tuple[float, bool]] = []
    pending: float | None = None
    for k in range(len(signals)):
        if pending is not None and decelerating[k] and signals.time_s[k] > pending:
            responses.append((float(signals.time_s[k]) - pending, False))
            pending = None
        onset = braking[k] and (k == 0 or not braking[k - 1]) and moving[k]
        if pending is None and onset:
            pending = float(signals.time_s[k])
    if pending is not None:
        responses.append((signals.duration_s - pending, True))
    return responses


def _first_offset(mask: BoolArray, offset_s: FloatArray) -> float:
    """Return the offset of the first True entry, NaN if there is none."""
    hits = np.flatnonzero(mask)
    return float(offset_s[hits[0]]) if hits.size else NAN


def _event_features(
    signals: RunSignals, anchor: AnchorEvent | None, ttc_s: FloatArray, config: FeatureConfig
) -> dict[str, float]:
    names = (
        "event_brake_command_onset_s",
        "event_deceleration_onset_s",
        "event_min_obs_ttc_s",
        "event_speed_drop_mps",
        "event_max_deceleration_mps2",
    )
    if anchor is None:
        return dict.fromkeys(names, NAN)
    relative = signals.time_s - anchor.time_s
    tolerance = 1e-6
    after = (relative >= -tolerance) & (relative <= config.window_after_s + tolerance)
    window = (relative >= -config.window_before_s - tolerance) & after
    threshold = -config.brake_threshold_mps2
    at_anchor = np.flatnonzero(np.abs(relative) <= tolerance)
    speeds_after = signals.ego_speed_mps[after]
    drop = (
        float(signals.ego_speed_mps[at_anchor[0]] - speeds_after.min())
        if at_anchor.size and speeds_after.size
        else NAN
    )
    deceleration = np.maximum(0.0, -signals.ego_acceleration_mps2[after])
    return {
        "event_brake_command_onset_s": _first_offset(
            after & (signals.command_mps2 <= threshold), relative
        ),
        "event_deceleration_onset_s": _first_offset(
            after & (signals.ego_acceleration_mps2 <= threshold), relative
        ),
        "event_min_obs_ttc_s": _min(np.where(window, ttc_s, np.nan)),
        "event_speed_drop_mps": drop,
        "event_max_deceleration_mps2": float(deceleration.max()) if deceleration.size else NAN,
    }


def _controller_features(signals: RunSignals) -> dict[str, float]:
    names = (
        "state_transition_count",
        "aeb_activation_count",
        "aeb_active_duration_s",
        "following_fraction",
        "standstill_duration_s",
    )
    if any(state == "" for state in signals.state):
        return dict.fromkeys(names, NAN)
    states = np.array(signals.state)
    durations = interval_durations(signals.time_s)
    return {
        "state_transition_count": float(np.sum(states[1:] != states[:-1])),
        "aeb_activation_count": float(_count_rising(signals.aeb_active)),
        "aeb_active_duration_s": float(np.sum(durations[signals.aeb_active])),
        "following_fraction": float(np.mean(states == ControllerState.FOLLOWING.value)),
        "standstill_duration_s": float(np.sum(durations[states == ControllerState.STOPPED.value])),
    }


def restricted_features(
    signals: RunSignals,
    anchor: AnchorEvent | None,
    period_s: float,
    config: FeatureConfig | None = None,
) -> dict[str, float]:
    """Compute every restricted feature of one run.

    Args:
        signals: The run's public signals.
        anchor: The scenario's anchor event, ``None`` if it has none.
        period_s: The scenario's control period.
        config: Extraction settings; the defaults if ``None``.

    Returns:
        One value per name in ``feature_names(FeatureSet.RESTRICTED)``, NaN where undefined.
    """
    config = config or FeatureConfig()
    safety = config.safety
    t = signals.time_s
    gap = signals.lead_distance_m
    ttc = time_to_collision(gap, signals.lead_relative_speed_mps, safety.ttc_min_closing_speed_mps)
    with np.errstate(divide="ignore", invalid="ignore"):
        headway = np.where(
            signals.ego_speed_mps >= safety.headway_min_speed_mps,
            np.maximum(gap, 0.0) / signals.ego_speed_mps,
            np.nan,
        )
    speed = signals.ego_speed_mps
    jerks = jerk(t, signals.ego_acceleration_mps2)
    rate, mean_speed = distance_rate(signals)
    rate_residual = rate - mean_speed
    residual, moving = command_residual(signals, config)
    braking_before = np.zeros(len(signals), dtype=bool)
    braking_before[1:] = signals.command_mps2[:-1] <= -config.brake_threshold_mps2
    responses = brake_responses(signals, config)
    lead = signals.lead_detected
    values: dict[str, float] = {
        "obs_min_ttc_s": _min(ttc),
        "obs_min_distance_m": _min(gap),
        "obs_min_time_headway_s": _min(headway),
        "obs_critical_ttc_duration_s": critical_duration(ttc, t, safety.critical_ttc_s),
        "ego_speed_mean_mps": float(np.mean(speed)),
        "ego_speed_std_mps": float(np.std(speed)),
        "ego_speed_drop_mps": float(np.max(np.maximum.accumulate(speed) - speed)),
        "ego_max_deceleration_mps2": float(np.max(np.maximum(0.0, -signals.ego_acceleration_mps2))),
        "jerk_rms_mps3": _rms(jerks),
        "jerk_max_abs_mps3": _max(np.abs(jerks)),
        "jerk_p95_abs_mps3": _percentile_abs(jerks, 95.0),
        "distance_rate_residual_rms_mps": _rms(rate_residual),
        "distance_rate_residual_max_abs_mps": _max(np.abs(rate_residual)),
        "distance_rate_residual_median_abs_mps": _median_abs(rate_residual),
        "relative_speed_lag_s": relative_speed_lag(rate, mean_speed, period_s, config),
        "lead_detected_fraction": float(np.mean(lead)),
        "lead_dropout_count": float(np.sum(lead[:-1] & ~lead[1:])),
        "estimated_lead_acceleration_max_abs_mps2": _max(
            np.abs(signals.estimated_lead_acceleration_mps2)
        ),
        "command_residual_rms_mps2": _rms(np.where(moving, residual, np.nan)),
        "command_residual_max_abs_mps2": _max(np.abs(np.where(moving, residual, np.nan))),
        "brake_command_residual_rms_mps2": _rms(
            np.where(moving & braking_before, residual, np.nan)
        ),
        "brake_response_delay_s": max((d for d, _ in responses), default=NAN),
        "brake_response_censored_count": float(sum(censored for _, censored in responses)),
    }
    values.update(_controller_features(signals))
    values.update(_event_features(signals, anchor, ttc, config))
    return {name: values[name] for name in feature_names(FeatureSet.RESTRICTED)}
