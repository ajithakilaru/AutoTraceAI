"""Tests that blind code cannot reach ground truth, and that the schemas are documented."""

import ast
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import BaseModel

from autotrace_ai import data_dictionary
from autotrace_ai.schemas import unit_of
from tests.conftest import REPO_ROOT

PACKAGE_DIR = REPO_ROOT / "src" / "autotrace_ai"

BLIND_PATHS = [
    "schemas",
    "scenarios",
    "interfaces/blind.py",
    "simulation/controllers.py",
    "control",
    "diagnosis",
    "counterfactual",
    "minimization",
    "regression",
    "agents",
    "dashboard",
    # The public half of the experiment store: blind code reads its data through these.
    "storage/public.py",
    "storage/catalog.py",
    "storage/columns.py",
    "storage/layout.py",
    "storage/parquet.py",
]
FORBIDDEN_PREFIXES = ("autotrace_ai.ground_truth", "autotrace_ai.faults")

# Fault labels and fault configurations are visible to the simulation execution layer
# and, later, the benchmark evaluator only. These are the only modules that may import
# them; the ground_truth package root re-exports them, so importing it counts too.
FAULT_MODULES = ("autotrace_ai.ground_truth.faults", "autotrace_ai.faults")
FAULT_READERS = [
    "ground_truth",  # defines the fault schemas
    "faults",  # fault injection and experiment execution
    "interfaces/execution.py",  # the FaultInjector protocol
    "cli.py",  # operator front end of the execution layer: `compare`, `generate-dataset`
    "storage/private.py",  # the ground-truth half of the experiment store
    "datasets",  # dataset generation: plans faults, stores labels, reports distributions
    "data_dictionary.py",  # documents the private schemas
]

ALL_MODELS = data_dictionary.PUBLIC_MODELS + data_dictionary.PRIVATE_MODELS

# Float fields whose unit is stated by a neighbouring `unit` field instead of the name.
UNIT_GIVEN_BY_UNIT_FIELD = {"threshold", "value"}
# Mappings whose keys carry the unit suffix; the model validates every key.
UNIT_GIVEN_BY_KEY = {"parameters"}


def _python_files(relative: str) -> list[Path]:
    path = PACKAGE_DIR / relative
    return [path] if path.is_file() else sorted(path.rglob("*.py"))


def _imported_modules(path: Path) -> list[tuple[str, int]]:
    """Return ``(module, relative level)`` for every import statement in a file."""
    found: list[tuple[str, int]] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found.extend((alias.name, 0) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            found.append((node.module or "", node.level))
    return found


@pytest.mark.parametrize("relative", BLIND_PATHS)
def test_blind_code_does_not_import_ground_truth(relative: str) -> None:
    files = _python_files(relative)
    assert files, f"no Python files found under {relative}"
    for path in files:
        for module, level in _imported_modules(path):
            assert level == 0, f"{path}: use absolute imports so the boundary can be checked"
            assert not module.startswith(FORBIDDEN_PREFIXES), f"{path} imports {module}"


def test_importing_public_code_does_not_load_ground_truth() -> None:
    code = (
        "import sys, autotrace_ai.schemas, autotrace_ai.scenarios, autotrace_ai.control, "
        "autotrace_ai.interfaces.blind, autotrace_ai.storage.public; "
        "sys.exit(any(m.startswith(('autotrace_ai.ground_truth', 'autotrace_ai.faults')) "
        "for m in sys.modules))"
    )
    completed = subprocess.run([sys.executable, "-c", code], check=False)
    assert completed.returncode == 0


def _reads_fault_labels(module: str) -> bool:
    return module == "autotrace_ai.ground_truth" or module.startswith(FAULT_MODULES)


def test_only_the_execution_layer_imports_fault_labels() -> None:
    allowed = {path for relative in FAULT_READERS for path in _python_files(relative)}
    readers = sorted(
        path.relative_to(PACKAGE_DIR).as_posix()
        for path in PACKAGE_DIR.rglob("*.py")
        if path not in allowed
        and any(_reads_fault_labels(module) for module, _ in _imported_modules(path))
    )
    assert readers == [], f"modules outside the execution layer read fault labels: {readers}"


def test_public_models_have_no_fault_fields() -> None:
    for model in data_dictionary.PUBLIC_MODELS:
        for name in model.model_fields:
            assert "fault" not in name, f"{model.__name__}.{name}"
            assert name != "experiment_hash", model.__name__


def _holds_float(model: type[BaseModel], name: str) -> bool:
    return "float" in str(model.model_fields[name].annotation)


@pytest.mark.parametrize("model", ALL_MODELS, ids=lambda model: model.__name__)
def test_every_physical_quantity_names_its_unit(model: type[BaseModel]) -> None:
    for name in model.model_fields:
        exempt = UNIT_GIVEN_BY_UNIT_FIELD | UNIT_GIVEN_BY_KEY
        if _holds_float(model, name) and name not in exempt:
            assert unit_of(name) is not None, f"{model.__name__}.{name} has no unit suffix"


@pytest.mark.parametrize("model", ALL_MODELS, ids=lambda model: model.__name__)
def test_every_field_and_model_is_described(model: type[BaseModel]) -> None:
    assert model.__doc__
    for name, field in model.model_fields.items():
        assert field.description, f"{model.__name__}.{name} has no description"


def test_data_dictionary_is_up_to_date() -> None:
    documented = (REPO_ROOT / "docs" / "data_dictionary.md").read_text(encoding="utf-8")
    assert documented == data_dictionary.render(), (
        "docs/data_dictionary.md is stale; run: uv run python -m autotrace_ai.data_dictionary"
    )


def test_data_dictionary_covers_every_model() -> None:
    text = data_dictionary.render()
    for model in ALL_MODELS:
        assert f"### {model.__name__}\n" in text


def test_only_the_backend_module_imports_the_simulator() -> None:
    allowed = PACKAGE_DIR / "simulation" / "highway_env_backend.py"
    simulator_modules = ("highway_env", "gymnasium", "pygame")
    for path in sorted(PACKAGE_DIR.rglob("*.py")):
        if path == allowed:
            continue
        for module, _ in _imported_modules(path):
            assert not module.startswith(simulator_modules), f"{path} imports {module}"


ML_AND_LLM_LIBRARIES = (
    "sklearn",
    "torch",
    "tensorflow",
    "langgraph",
    "langchain",
    "anthropic",
    "openai",
    "transformers",
)


@pytest.mark.parametrize("relative", ["safety", "telemetry"])
def test_safety_evaluation_uses_no_ml_or_llm(relative: str) -> None:
    files = _python_files(relative)
    assert files
    for path in files:
        for module, _ in _imported_modules(path):
            assert not module.startswith(ML_AND_LLM_LIBRARIES), f"{path} imports {module}"


def test_importing_the_safety_oracle_does_not_load_fault_injection() -> None:
    # The oracle imports ground_truth.evaluation; the ground_truth package's __init__
    # then also loads the fault *schema* module as a side effect. No safety module
    # refers to it (test_only_the_execution_layer_imports_fault_labels), and the fault
    # injection code itself is never loaded.
    code = (
        "import sys, autotrace_ai.safety.evaluator, autotrace_ai.safety.signature, "
        "autotrace_ai.telemetry.recording; "
        "sys.exit(any(m.startswith('autotrace_ai.faults') for m in sys.modules))"
    )
    completed = subprocess.run([sys.executable, "-c", code], check=False)
    assert completed.returncode == 0
