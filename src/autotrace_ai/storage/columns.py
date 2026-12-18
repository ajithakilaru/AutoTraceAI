"""Flat Parquet columns for Pydantic models, and back.

A per-step record such as :class:`~autotrace_ai.schemas.TelemetrySample` is nested.
Parquet and DuckDB work best with flat, typed columns, so a nested field becomes one
column per leaf, named with ``__`` between the levels: ``ego__speed_mps``. A tuple of
scalars becomes a list column. The Arrow type of each column comes from the model's
annotations, so a column has the same type in every file, even if all its values are
null.

Reading back, a nested model that may be null is null exactly when all its columns are
null. That is unambiguous for the models stored here, because each has a required
field. Floats are stored as 64-bit IEEE values, so a round trip is exact.
"""

import types
from collections.abc import Mapping
from enum import Enum
from typing import Annotated, Any, Literal, Union, get_args, get_origin

import pyarrow as pa
from pydantic import BaseModel

SEPARATOR = "__"
"""Joins the names of nested fields into a column name."""


def _strip(annotation: Any) -> tuple[Any, bool]:
    """Return the annotation without ``Annotated`` and ``None``, and whether it allowed None."""
    nullable = False
    while True:
        origin = get_origin(annotation)
        if origin is Annotated:
            annotation = get_args(annotation)[0]
        elif origin in (Union, types.UnionType):
            members = [arg for arg in get_args(annotation) if arg is not type(None)]
            nullable = nullable or len(members) < len(get_args(annotation))
            if len(members) != 1:
                raise TypeError(f"unions of several types are not supported: {annotation}")
            annotation = members[0]
        else:
            return annotation, nullable


def _is_model(annotation: Any) -> bool:
    return isinstance(annotation, type) and issubclass(annotation, BaseModel)


def _scalar_type(annotation: Any) -> pa.DataType:
    if get_origin(annotation) is Literal:
        annotation = type(get_args(annotation)[0])
    if annotation is bool:
        return pa.bool_()
    if annotation is int:
        return pa.int64()
    if annotation is float:
        return pa.float64()
    if annotation is str or (isinstance(annotation, type) and issubclass(annotation, Enum)):
        return pa.string()
    raise TypeError(f"no Parquet column type for {annotation!r}")


def _leaves(model: type[BaseModel], prefix: str) -> list[tuple[str, Any, bool, bool]]:
    """Return ``(column, annotation, nullable, is_list)`` for every leaf field."""
    leaves: list[tuple[str, Any, bool, bool]] = []
    for name, field in model.model_fields.items():
        annotation, nullable = _strip(field.annotation)
        column = prefix + name
        if _is_model(annotation):
            for sub in _leaves(annotation, column + SEPARATOR):
                leaves.append((sub[0], sub[1], sub[2] or nullable, sub[3]))
        elif get_origin(annotation) is tuple:
            item, _ = _strip(get_args(annotation)[0])
            if _is_model(item):
                raise TypeError(f"{model.__name__}.{name}: tuples of models are not flattened")
            leaves.append((column, item, nullable, True))
        else:
            leaves.append((column, annotation, nullable, False))
    return leaves


def arrow_schema(model: type[BaseModel], *, leading: Mapping[str, pa.DataType] = {}) -> pa.Schema:
    """Return the flat Arrow schema of ``model``.

    Args:
        model: The record model, for example ``TelemetrySample``.
        leading: Extra columns placed first, for example ``{"run_id": pa.string()}``.
    """
    fields = [pa.field(name, data_type, nullable=False) for name, data_type in leading.items()]
    for column, annotation, nullable, is_list in _leaves(model, ""):
        data_type = _scalar_type(annotation)
        if is_list:
            data_type = pa.list_(data_type)
        fields.append(pa.field(column, data_type, nullable=nullable))
    return pa.schema(fields)


def _flatten_into(
    row: dict[str, Any], data: Mapping[str, Any] | None, model: type[BaseModel], prefix: str
) -> None:
    for name, field in model.model_fields.items():
        annotation, _ = _strip(field.annotation)
        column = prefix + name
        value = None if data is None else data.get(name)
        if _is_model(annotation):
            _flatten_into(row, value, annotation, column + SEPARATOR)
        else:
            row[column] = list(value) if isinstance(value, (list, tuple)) else value


def flatten(record: BaseModel) -> dict[str, Any]:
    """Return ``record`` as one flat row, keyed by column name."""
    row: dict[str, Any] = {}
    _flatten_into(row, record.model_dump(mode="json"), type(record), "")
    return row


def _unflatten(row: Mapping[str, Any], model: type[BaseModel], prefix: str) -> dict[str, Any]:
    data: dict[str, Any] = {}
    for name, field in model.model_fields.items():
        annotation, nullable = _strip(field.annotation)
        column = prefix + name
        if _is_model(annotation):
            nested = _unflatten(row, annotation, column + SEPARATOR)
            all_null = all(value is None for value in _values(nested))
            data[name] = None if nullable and all_null else nested
        else:
            data[name] = row[column]
    return data


def _values(data: Mapping[str, Any]) -> list[Any]:
    values: list[Any] = []
    for value in data.values():
        values.extend(_values(value) if isinstance(value, dict) else [value])
    return values


def unflatten(row: Mapping[str, Any], model: type[BaseModel]) -> dict[str, Any]:
    """Return the nested data of one flat row, ready for ``model.model_validate``."""
    return _unflatten(row, model, "")
