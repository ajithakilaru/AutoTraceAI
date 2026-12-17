"""Shared building blocks for all schema models: base class, identifiers and units."""

from typing import Annotated, Final

from pydantic import BaseModel, ConfigDict, StringConstraints

SCHEMA_VERSION: Final = 1
"""Version of the schema set. Increase it on any incompatible change."""

EGO_ACTOR_ID: Final = "ego"
"""Reserved identifier of the vehicle under test."""

MAX_SCENARIO_DURATION_S: Final = 300.0
MAX_SPEED_MPS: Final = 70.0
MAX_LANE_INDEX: Final = 5

ActorId = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,31}$")]
RunId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")]
Sha256Hex = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class StrictModel(BaseModel):
    """Base for every schema model.

    Instances are immutable, unknown fields are rejected, and NaN and infinity are
    not accepted for any number.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


# Field-name suffix -> SI unit. Longer suffixes come first so "_mps2" wins over "_s".
_UNIT_SUFFIXES: Final[tuple[tuple[str, str], ...]] = (
    ("_per_s2", "1/s²"),
    ("_per_s", "1/s"),
    ("_mps3", "m/s³"),
    ("_mps2", "m/s²"),
    ("_mps", "m/s"),
    ("_rad", "rad"),
    ("_m", "m"),
    ("_s", "s"),
)


def unit_of(field_name: str) -> str | None:
    """Return the SI unit encoded in a field name's suffix, or ``None`` if there is none.

    Every physical quantity in the schemas carries its unit in its name, for example
    ``initial_speed_mps``. A file that uses another unit therefore uses another field
    name and is rejected as an unknown field.
    """
    for suffix, unit in _UNIT_SUFFIXES:
        if field_name.endswith(suffix):
            return unit
    return None
