"""The version of the driving software under test: observation processing and controller.

A version is ordinary, public configuration of code in :mod:`autotrace_ai.systems`. It is not
an injected fault: a defect of a version is in what its own code does, and a correction
changes that code path or its configuration.
"""

from enum import StrEnum
from typing import Literal, Self

from pydantic import Field, model_validator

from autotrace_ai.hashing import model_hash
from autotrace_ai.schemas.base import StrictModel


class Pipeline(StrEnum):
    """Which implementation processes observations and commands."""

    BASIC = "basic"
    """The original one: ideal lead observation, controller commands passed on at once."""
    CONFIGURABLE = "configurable"
    """Adds a choice of gap method, speed smoothing and brake queue."""


class GapMethod(StrEnum):
    """How the gap to the lead is computed from the two vehicles."""

    BUMPER_TO_BUMPER = "bumper_to_bumper"
    """Between the ego's front and the lead's rear, which is what the controller expects."""
    CENTRE_TO_CENTRE = "centre_to_centre"
    """Between the vehicle centres. Too large by half of both lengths: a defect."""


class SystemVersion(StrictModel):
    """One version of the simulation-only driving software."""

    schema_version: Literal[1] = Field(default=1, description="Schema version of this file.")
    name: str = Field(
        pattern=r"^[a-z][a-z0-9_]{0,63}$", description="Version name. Not part of the hash."
    )
    description: str = Field(
        default="", max_length=500, description="What is special. Not part of the hash."
    )
    pipeline: Pipeline = Field(description="Implementation used.")
    gap_method: GapMethod = Field(
        default=GapMethod.BUMPER_TO_BUMPER, description="How the observed gap is computed."
    )
    relative_speed_window_steps: int = Field(
        default=1,
        ge=1,
        le=100,
        description="Control steps over which the relative speed is averaged. 1 is no smoothing.",
    )
    brake_queue_steps: int = Field(
        default=0,
        ge=0,
        le=100,
        description="Control steps every brake command waits in a queue. 0 is no queue.",
    )

    @model_validator(mode="after")
    def _basic_has_no_options(self) -> Self:
        changed = (
            self.gap_method is not GapMethod.BUMPER_TO_BUMPER
            or self.relative_speed_window_steps != 1
            or self.brake_queue_steps != 0
        )
        if self.pipeline is Pipeline.BASIC and changed:
            raise ValueError("the basic pipeline has no options")
        return self

    def system_hash(self) -> str:
        """Return the SHA-256 identifier of what the version does."""
        return model_hash(self, exclude={"name", "description"})
