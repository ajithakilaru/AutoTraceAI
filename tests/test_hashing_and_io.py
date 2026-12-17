"""Tests for deterministic hashing and JSON round trips."""

import json
import random
from pathlib import Path

import pytest
from pydantic import ValidationError

from autotrace_ai.ground_truth import ExperimentSpec, FaultConfig, GroundTruthTrace
from autotrace_ai.hashing import canonical_json
from autotrace_ai.schemas import (
    ScenarioConfig,
    SimulationResult,
    from_json,
    load_json,
    load_scenario,
    save_json,
    to_json,
)
from tests.conftest import (
    FAULT_DIR,
    FAULT_NAMES,
    SCENARIO_DIR,
    SCENARIO_NAMES,
    scenario_dict,
    set_path,
)
from tests.test_run_schemas import make_metadata, make_sample, make_world

# Golden values. They change only when the schema or an example file changes; update
# them deliberately, because every stored run hash changes at the same moment.
GOLDEN_SCENARIO_HASHES = {
    "emergency_braking": "48d0cb9c4ce096a498e59720e07c19a3431d29e5d4d3b27503b9db887839f9f6",
    "cut_in": "ceaf8189a0393999460e4514f2072da90f835f49be5ce3280fd26c4bbda348a5",
    "stop_and_go": "552baf8210fa296d4b54f12c662b7eac79aa60eb8d4a3e000a549dde7ed35dfd",
}


def _hash(data: dict[str, object]) -> str:
    return ScenarioConfig.model_validate(data).scenario_hash()


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_scenario_hash_matches_golden_value(name: str) -> None:
    assert (
        load_scenario(SCENARIO_DIR / f"{name}.json").scenario_hash()
        == (GOLDEN_SCENARIO_HASHES[name])
    )


def test_scenario_hashes_are_distinct() -> None:
    assert len(set(GOLDEN_SCENARIO_HASHES.values())) == 3


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_hash_ignores_key_and_list_order(name: str) -> None:
    data = scenario_dict(name)
    shuffled = dict(reversed(list(data.items())))
    for key in ("actors", "events", "safety_requirements"):
        shuffled[key] = list(reversed(data[key]))
    assert _hash(shuffled) == _hash(data)


def test_hash_ignores_name_and_description() -> None:
    data = scenario_dict("cut_in")
    renamed = set_path(set_path(data, ("name",), "another_label"), ("description",), "Other text.")
    assert _hash(renamed) == _hash(data)


def test_hash_ignores_integer_versus_float_notation() -> None:
    data = scenario_dict("emergency_braking")
    assert _hash(set_path(data, ("ego", "initial_speed_mps"), 30)) == _hash(data)


def test_hash_ignores_explicitly_written_defaults() -> None:
    data = scenario_dict("emergency_braking")
    assert _hash(set_path(data, ("ego", "length_m"), 5.0)) == _hash(data)


def test_hash_treats_negative_zero_as_zero() -> None:
    data = scenario_dict("stop_and_go")
    assert _hash(set_path(data, ("events", 0, "target_speed_mps"), -0.0)) == _hash(data)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("simulation", "seed"), 43),
        (("ego", "initial_speed_mps"), 29.9),
        (("events", 0, "start_time_s"), 5.1),
        (("controller", "parameters", "time_headway_s"), 1.7),
        (("controller", "parameters", "name"), "v2_other"),
        (("controller", "parameters", "aeb_enabled"), False),
        (("safety_requirements", 1, "threshold"), 1.6),
        (("lane_width_m",), 3.6),
    ],
)
def test_hash_changes_with_any_behavioural_field(path: tuple[str | int, ...], value: float) -> None:
    data = scenario_dict("emergency_braking")
    assert _hash(set_path(data, path, value)) != _hash(data)


def test_hash_is_stable_across_repeated_shuffles() -> None:
    data = scenario_dict("stop_and_go")
    rng = random.Random(0)
    hashes = set()
    for _ in range(20):
        events = list(data["events"])
        rng.shuffle(events)
        hashes.add(_hash(data | {"events": events}))
    assert len(hashes) == 1


def test_canonical_json_is_compact_and_sorted() -> None:
    fault = load_json(FAULT_DIR / "braking_response_delay.json", FaultConfig)
    assert canonical_json(fault) == (
        '{"activation_time_s":0.0,"bias_m":null,"delay_s":0.6,'
        '"fault_type":"braking_response_delay"}'
    )


def test_experiment_hash_differs_for_every_fault() -> None:
    scenario = load_scenario(SCENARIO_DIR / "emergency_braking.json")
    hashes = {
        ExperimentSpec(
            scenario=scenario, fault=load_json(FAULT_DIR / f"{name}.json", FaultConfig)
        ).experiment_hash()
        for name in FAULT_NAMES
    }
    assert len(hashes) == len(FAULT_NAMES)
    assert scenario.scenario_hash() not in hashes


# --- serialisation -----------------------------------------------------------------


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_scenario_round_trip_through_file(name: str, tmp_path: Path) -> None:
    original = load_scenario(SCENARIO_DIR / f"{name}.json")
    path = tmp_path / "scenario.json"
    save_json(original, path)
    restored = load_scenario(path)
    assert restored == original
    assert restored.scenario_hash() == original.scenario_hash()


def test_saved_file_is_plain_json_with_unix_newlines(tmp_path: Path) -> None:
    path = tmp_path / "scenario.json"
    save_json(load_scenario(SCENARIO_DIR / "cut_in.json"), path)
    raw = path.read_bytes()
    assert b"\r" not in raw
    assert raw.endswith(b"\n")
    assert json.loads(raw)["scenario_type"] == "cut_in"


@pytest.mark.parametrize("name", FAULT_NAMES)
def test_fault_round_trip(name: str) -> None:
    original = load_json(FAULT_DIR / f"{name}.json", FaultConfig)
    assert from_json(to_json(original), FaultConfig) == original


def test_simulation_result_round_trip() -> None:
    original = SimulationResult.model_validate(
        {
            "metadata": make_metadata(),
            "samples": [make_sample(0, 0.0), make_sample(1, 0.1)],
            "termination_reason": "collision",
            "collision_time_s": 0.1,
        }
    )
    assert from_json(to_json(original), SimulationResult) == original


def test_ground_truth_trace_round_trip() -> None:
    original = GroundTruthTrace(run_id="run-0001", samples=(make_world(0, 0.0),))
    assert from_json(to_json(original), GroundTruthTrace) == original


def test_malformed_json_is_rejected() -> None:
    with pytest.raises(ValidationError):
        from_json('{"scenario_type": ', ScenarioConfig)


def test_json_of_the_wrong_model_is_rejected() -> None:
    fault_text = (FAULT_DIR / "nominal.json").read_text(encoding="utf-8")
    with pytest.raises(ValidationError):
        from_json(fault_text, ScenarioConfig)


def test_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_scenario(tmp_path / "missing.json")
