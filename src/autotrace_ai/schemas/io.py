"""JSON serialisation and deserialisation for schema models."""

import json
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from autotrace_ai.schemas.scenario import ScenarioConfig

ModelT = TypeVar("ModelT", bound=BaseModel)


def to_json(model: BaseModel) -> str:
    """Return ``model`` as indented JSON text ending in a newline."""
    return json.dumps(model.model_dump(mode="json"), indent=2) + "\n"


def from_json(text: str, model_type: type[ModelT]) -> ModelT:
    """Parse and validate JSON text as ``model_type``.

    Raises:
        pydantic.ValidationError: If the text is not valid JSON or fails validation.
    """
    return model_type.model_validate_json(text)


def save_json(model: BaseModel, path: Path) -> None:
    """Write ``model`` to ``path`` as UTF-8 JSON with Unix line endings."""
    path.write_text(to_json(model), encoding="utf-8", newline="\n")


def load_json(path: Path, model_type: type[ModelT]) -> ModelT:
    """Read and validate a JSON file as ``model_type``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        pydantic.ValidationError: If the file is not valid JSON or fails validation.
    """
    return from_json(path.read_text(encoding="utf-8"), model_type)


def load_scenario(path: Path) -> ScenarioConfig:
    """Read and validate a scenario configuration file."""
    return load_json(path, ScenarioConfig)
