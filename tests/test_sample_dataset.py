"""Tests for the committed sample dataset in ``datasets/sample``.

Regenerate it deliberately, and only after a change that alters simulated behaviour or
the run keys (for example a version bump), with::

    uv run autotrace-ai generate-dataset configs/datasets/sample_v1.json --store datasets/sample

after deleting the directory.
"""

from pathlib import Path

from autotrace_ai.datasets.runner import generate_dataset
from autotrace_ai.datasets.validation import validate_dataset
from autotrace_ai.ground_truth.dataset import DatasetConfig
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


def test_regenerating_the_sample_reproduces_it(tmp_path: Path) -> None:
    generate_dataset(tmp_path, load_json(RECIPE, DatasetConfig), HighwayEnvBackend)
    with (
        GroundTruthStore(SAMPLE, read_only=True) as committed,
        GroundTruthStore(tmp_path, read_only=True) as regenerated,
    ):
        assert regenerated.dataset_digest("sample_v1") == committed.dataset_digest("sample_v1")
        assert [e.run_id for e in regenerated.plan("sample_v1")] == [
            e.run_id for e in committed.plan("sample_v1")
        ]
