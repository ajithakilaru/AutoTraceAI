"""Tests for parameterized scenario sampling: Latin hypercube, constraints, variants."""

import numpy as np
import pytest
from pydantic import ValidationError

from autotrace_ai.scenarios.feasibility import check_feasibility
from autotrace_ai.scenarios.sampling import (
    PARAMETER_SPACES,
    TYPE_CODES,
    base_scenario,
    build_scenario,
    latin_hypercube,
    perturb,
    sample_parameters,
)
from autotrace_ai.schemas.dataset import BaseScenario, SamplingMethod
from autotrace_ai.schemas.io import load_json
from autotrace_ai.schemas.scenario import ControllerParameters, ScenarioType
from tests.conftest import REPO_ROOT

CONTROLLER = load_json(
    REPO_ROOT / "configs" / "controllers" / "v1_clean.json", ControllerParameters
)


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


@pytest.mark.parametrize("count", [1, 7, 25])
def test_latin_hypercube_has_one_point_per_stratum(count: int) -> None:
    points = latin_hypercube(count, 5, _rng(3))
    assert points.shape == (count, 5)
    assert ((points >= 0) & (points < 1)).all()
    for dimension in range(5):
        strata = sorted(int(value * count) for value in points[:, dimension])
        assert strata == list(range(count))


def test_latin_hypercube_is_seeded() -> None:
    assert np.array_equal(latin_hypercube(10, 4, _rng(1)), latin_hypercube(10, 4, _rng(1)))
    assert not np.array_equal(latin_hypercube(10, 4, _rng(1)), latin_hypercube(10, 4, _rng(2)))


def test_latin_hypercube_rejects_empty_designs() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        latin_hypercube(0, 3, _rng(0))


@pytest.mark.parametrize("scenario_type", list(ScenarioType))
@pytest.mark.parametrize("method", list(SamplingMethod))
def test_sampled_points_are_in_range_accepted_and_feasible(
    scenario_type: ScenarioType, method: SamplingMethod
) -> None:
    space = PARAMETER_SPACES[scenario_type]
    result = sample_parameters(scenario_type, 12, _rng(11), CONTROLLER, method)
    assert len(result.points) == 12
    assert result.method is method
    assert sum(result.rejection_reasons.values()) == result.rejected
    for point in result.points:
        assert set(point) == {r.name for r in space.ranges}
        for parameter in space.ranges:
            assert parameter.low <= point[parameter.name] <= parameter.high
            assert type(point[parameter.name]) is float
        assert space.rejection(point, CONTROLLER) is None
        scenario = build_scenario(scenario_type, point, CONTROLLER, seed=1, name="probe")
        assert scenario.scenario_type is scenario_type
        assert check_feasibility(scenario) == ()


def test_sampling_is_reproducible_from_the_generator_seed() -> None:
    first = sample_parameters(ScenarioType.CUT_IN, 8, _rng(5), CONTROLLER)
    again = sample_parameters(ScenarioType.CUT_IN, 8, _rng(5), CONTROLLER)
    other = sample_parameters(ScenarioType.CUT_IN, 8, _rng(6), CONTROLLER)
    assert first == again
    assert first.points != other.points


def test_constraints_reject_a_cut_in_that_starts_behind_the_ego() -> None:
    space = PARAMETER_SPACES[ScenarioType.CUT_IN]
    point = space.point([0.5] * len(space.ranges))
    assert space.rejection(point, CONTROLLER) is None
    behind = point | {"initial_gap_m": 10.0, "speed_difference_mps": 8.0}
    rejection = space.rejection(behind, CONTROLLER)
    assert rejection is not None
    assert rejection[0] == "cut_in_ahead"


def test_rejections_are_counted_by_constraint() -> None:
    result = sample_parameters(ScenarioType.CUT_IN, 30, _rng(9), CONTROLLER)
    assert result.rejected > 0
    assert set(result.rejection_reasons) <= {
        "cut_in_ahead",
        "cut_in_speeds",
        "cut_in_timing",
        "invalid",
        "infeasible",
    }


def test_perturbed_variants_stay_close_and_valid() -> None:
    space = PARAMETER_SPACES[ScenarioType.STOP_AND_GO]
    base = sample_parameters(ScenarioType.STOP_AND_GO, 1, _rng(2), CONTROLLER).points[0]
    rng = _rng(4)
    for _ in range(10):
        variant = perturb(ScenarioType.STOP_AND_GO, base, 5, rng, CONTROLLER)
        assert space.rejection(variant, CONTROLLER) is None
        for parameter in space.ranges:
            width = parameter.high - parameter.low
            # 5 % of the range, plus rounding to the parameter's decimals.
            assert abs(variant[parameter.name] - base[parameter.name]) <= 0.05 * width + 0.051


def test_base_scenario_identifiers_depend_on_the_point_only() -> None:
    point = sample_parameters(ScenarioType.EMERGENCY_BRAKING, 1, _rng(0), CONTROLLER).points[0]
    base = base_scenario(ScenarioType.EMERGENCY_BRAKING, point, SamplingMethod.LATIN_HYPERCUBE)
    assert base.base_scenario_id.startswith(TYPE_CODES[ScenarioType.EMERGENCY_BRAKING] + "_")
    again = base_scenario(
        ScenarioType.EMERGENCY_BRAKING, dict(reversed(point.items())), SamplingMethod.RANDOM
    )
    assert again.base_scenario_id == base.base_scenario_id
    moved = point | {"initial_gap_m": point["initial_gap_m"] + 0.1}
    other = base_scenario(ScenarioType.EMERGENCY_BRAKING, moved, SamplingMethod.LATIN_HYPERCUBE)
    assert other.base_scenario_id != base.base_scenario_id


def test_base_scenario_parameters_must_name_their_unit() -> None:
    with pytest.raises(ValidationError, match="unit"):
        BaseScenario(
            base_scenario_id="eb_0123456789ab",
            scenario_type=ScenarioType.EMERGENCY_BRAKING,
            sampling_method=SamplingMethod.RANDOM,
            parameters={"gap": 30.0},
        )
