"""The simulation's trigonometry is accurate and gives the same bits on every platform."""

import hashlib
import math
from collections.abc import Callable

import pytest

from autotrace_ai.simulation import portable_math as pm

ANGLES = [k * 0.0137 for k in range(-700, 701)] + [k * math.pi / 4 for k in range(-8, 9)]
UNIT = [k / 997 for k in range(-997, 998)]
SLOPES = [math.ldexp(k / 7, e) for k in range(-13, 14) for e in range(-20, 21, 4)]

CASES: list[tuple[str, Callable[[float], float], Callable[[float], float], list[float]]] = [
    ("sin", pm.sin, math.sin, ANGLES),
    ("cos", pm.cos, math.cos, ANGLES),
    ("tan", pm.tan, math.tan, UNIT),
    ("asin", pm.asin, math.asin, UNIT),
    ("atan", pm.atan, math.atan, SLOPES),
]
PLANE = [(y, x) for y in (-2.5, -0.1, -0.0, 0.0, 0.3, 7.0) for x in (-30.0, -0.2, 0.0, 0.7, 25.0)]

# SHA-256 over the exact bits of every value above. CI computes it on Linux and Windows.
DIGEST = "7447b917ed573bd1ee51669ff40b1d79f156659af69fcf5a44af9cd2fc8ce1f1"


@pytest.mark.parametrize(("name", "ours", "reference", "values"), CASES, ids=lambda v: str(v)[:4])
def test_functions_agree_with_the_c_library(
    name: str,
    ours: Callable[[float], float],
    reference: Callable[[float], float],
    values: list[float],
) -> None:
    for value in values:
        assert ours(value) == pytest.approx(reference(value), rel=1e-15, abs=1e-30), (name, value)


def test_atan2_agrees_in_every_quadrant_and_on_the_axes() -> None:
    for y, x in PLANE:
        ours, reference = pm.atan2(y, x), math.atan2(y, x)
        assert ours == pytest.approx(reference, rel=1e-15), (y, x)
        assert math.copysign(1.0, ours) == math.copysign(1.0, reference), (y, x)


def test_results_are_bit_identical_on_every_platform() -> None:
    digest = hashlib.sha256()
    for _, ours, _, values in CASES:
        for value in values:
            digest.update(ours(value).hex().encode())
    for y, x in PLANE:
        digest.update(pm.atan2(y, x).hex().encode())
    assert digest.hexdigest() == DIGEST


@pytest.mark.parametrize("value", [math.nan, math.inf, 1e6])
def test_angles_out_of_range_are_rejected(value: float) -> None:
    for function in (pm.sin, pm.cos, pm.tan):
        with pytest.raises(ValueError, match="angle"):
            function(value)


def test_invalid_arguments_are_rejected() -> None:
    with pytest.raises(ValueError, match=r"\[-1, 1\]"):
        pm.asin(1.0000001)
    with pytest.raises(ValueError, match="finite"):
        pm.atan2(math.nan, 1.0)
