"""Tests for the committed sample dataset in ``datasets/sample``.

Regenerate it deliberately, and only after a change that alters simulated behaviour or
the run keys (for example a version bump), with::

    uv run autotrace-ai generate-dataset configs/datasets/sample_v1.json --store datasets/sample

after deleting the directory.
"""

from pathlib import Path

import pytest

from autotrace_ai.datasets.plan import software_versions
from autotrace_ai.datasets.runner import generate_dataset
from autotrace_ai.datasets.validation import validate_dataset
from autotrace_ai.ground_truth.dataset import DatasetConfig
from autotrace_ai.ground_truth.reference import GroundTruthTrace
from autotrace_ai.hashing import model_hash
from autotrace_ai.schemas.io import load_json
from autotrace_ai.simulation.highway_env_backend import HighwayEnvBackend
from autotrace_ai.storage.private import GroundTruthStore
from autotrace_ai.storage.public import PublicStore
from tests.conftest import REPO_ROOT

SAMPLE = REPO_ROOT / "datasets" / "sample"
RECIPE = REPO_ROOT / "configs" / "datasets" / "sample_v1.json"


def test_the_sample_is_complete_and_valid() -> None:
    report = validate_dataset(SAMPLE, "sample_v1", deep=True)
    assert report.problems == ()
    assert report.checked_runs == 18


def test_the_sample_was_generated_from_the_committed_recipe() -> None:
    with GroundTruthStore(SAMPLE, read_only=True) as private:
        stored = private.dataset_config("sample_v1")
    assert stored is not None
    assert model_hash(stored) == model_hash(load_json(RECIPE, DatasetConfig))


def test_the_sample_has_its_manifests() -> None:
    with PublicStore(SAMPLE, read_only=True) as public:
        manifest = public.load_manifest("sample_v1")
    assert manifest.run_count == 18
    assert (SAMPLE / "public" / "manifests" / "sample_v1.json").is_file()
    assert (SAMPLE / "ground_truth" / "manifests" / "sample_v1.json").is_file()


def _first_differing_step(now: GroundTruthTrace, then: GroundTruthTrace) -> str:
    for index, (a, b) in enumerate(zip(now.samples, then.samples, strict=False)):
        if model_hash(a) != model_hash(b):
            return f"step {index} (t = {a.time_s:g} s)"
    return f"lengths {len(now.samples)} and {len(then.samples)}"


def _differences(regenerated: GroundTruthStore, committed: GroundTruthStore) -> list[str]:
    """Describe every planned run whose plan entry, trace or verdict differs."""
    now = regenerated.plan("sample_v1")
    then = committed.plan("sample_v1")
    if len(now) != len(then):
        return [f"plan sizes differ: {len(now)} and {len(then)}"]
    found = []
    for a, b in zip(now, then, strict=True):
        where = f"plan entry {a.plan_index} ({a.base_scenario_id}, {a.fault.fault_type})"
        if a.scenario_hash != b.scenario_hash:
            found.append(f"{where}: scenario hash {a.scenario_hash} != {b.scenario_hash}")
        elif a.run_id != b.run_id:
            found.append(f"{where}: run id {a.run_id} != {b.run_id} (run key inputs differ)")
        elif regenerated.trace_digest(a.run_id) != committed.trace_digest(b.run_id):
            step = _first_differing_step(
                regenerated.load_trace(a.run_id), committed.load_trace(b.run_id)
            )
            found.append(f"{where}: trace differs from {step}")
        elif (
            regenerated.load_evaluation(a.run_id).verdict
            != committed.load_evaluation(b.run_id).verdict
        ):
            found.append(f"{where}: verdict differs")
    return found


def test_regenerating_the_sample_reproduces_it(tmp_path: Path) -> None:
    generate_dataset(tmp_path, load_json(RECIPE, DatasetConfig), HighwayEnvBackend)
    with (
        GroundTruthStore(SAMPLE, read_only=True) as committed,
        GroundTruthStore(tmp_path, read_only=True) as regenerated,
    ):
        if regenerated.dataset_digest("sample_v1") != committed.dataset_digest("sample_v1"):
            detail = "\n  ".join(_differences(regenerated, committed) or ["none found"])
            pytest.fail(
                f"regenerated sample differs from datasets/sample:\n  {detail}"
                f"\n  running with  : {software_versions()}"
            )
