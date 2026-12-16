"""Deterministic content hashing for Pydantic models.

A hash identifies a configuration by its values. It must not depend on key order,
on the operating system, or on whether a number was written as ``30`` or ``30.0``.
"""

import hashlib
import json
from typing import Any

from pydantic import BaseModel


def _normalise(value: Any) -> Any:
    """Return ``value`` with every negative zero replaced by positive zero."""
    if isinstance(value, float):
        return value + 0.0  # -0.0 + 0.0 == 0.0, so both zeros serialise identically
    if isinstance(value, dict):
        return {key: _normalise(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_normalise(item) for item in value]
    return value


def canonical_json(model: BaseModel, *, exclude: set[str] | None = None) -> str:
    """Return the canonical JSON text of ``model``.

    Keys are sorted, separators are compact and output is ASCII, so equal models
    always give identical text.

    Args:
        model: The model to serialise.
        exclude: Top-level field names to leave out.
    """
    data = _normalise(model.model_dump(mode="json", exclude=exclude))
    return json.dumps(
        data, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )


def sha256_hex(text: str) -> str:
    """Return the SHA-256 hex digest of ``text`` encoded as UTF-8."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def model_hash(model: BaseModel, *, exclude: set[str] | None = None) -> str:
    """Return the SHA-256 hex digest of the canonical JSON of ``model``.

    Args:
        model: The model to hash.
        exclude: Top-level field names that do not take part in the hash.
    """
    return sha256_hex(canonical_json(model, exclude=exclude))
