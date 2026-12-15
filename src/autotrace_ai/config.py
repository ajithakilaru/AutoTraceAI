"""Project configuration: validated models, YAML loading and configuration hashing.

Every run is identified by the hash of the configuration that produced it, so the
hash must be identical for identical settings on every operating system.
"""

import hashlib
import json
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_serializer


class _StrictModel(BaseModel):
    """Base model: immutable, and unknown keys are an error instead of being dropped."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class ReproducibilityConfig(_StrictModel):
    """Settings that make a run repeatable."""

    seed: int = Field(default=42, ge=0, description="Master seed for all random generators.")


class PathsConfig(_StrictModel):
    """Output locations, relative to the repository root unless absolute."""

    data_dir: Path = Path("data")
    runs_dir: Path = Path("data/runs")

    @field_serializer("data_dir", "runs_dir")
    def _as_posix(self, value: Path) -> str:
        # Forward slashes everywhere, so the configuration hash matches across platforms.
        return value.as_posix()


class AutoTraceConfig(_StrictModel):
    """Root configuration for AutoTrace AI."""

    schema_version: int = Field(default=1, ge=1)
    reproducibility: ReproducibilityConfig = ReproducibilityConfig()
    paths: PathsConfig = PathsConfig()


def load_config(path: Path) -> AutoTraceConfig:
    """Load and validate a YAML configuration file.

    Args:
        path: Location of the YAML file.

    Returns:
        The validated configuration. Keys missing from the file take their defaults.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        pydantic.ValidationError: If the file has unknown keys or invalid values.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return AutoTraceConfig.model_validate(raw if raw is not None else {})


def config_hash(config: AutoTraceConfig) -> str:
    """Return the SHA-256 hex digest of the canonical JSON form of ``config``.

    The digest depends only on the configuration values, not on key order in the
    source file or on the operating system.
    """
    canonical = json.dumps(
        config.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
