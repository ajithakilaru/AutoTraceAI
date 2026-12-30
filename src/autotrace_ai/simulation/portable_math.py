"""Trigonometric functions that give the same bits on every platform.

``math.sin`` and its relatives call the C library of the operating system, and numpy
picks its own implementation by processor. Neither is required to round the last digit
in the same way, so a simulated trace could differ between Windows and Linux. The
functions here use only additions, subtractions, multiplications, divisions and square
roots of Python floats, whose results IEEE 754 defines exactly.

They follow the algorithms and coefficients of FDLIBM (Sun Microsystems, 1993, freely
distributable). ``sin``, ``cos``, ``atan`` and ``atan2`` are accurate to about one unit
in the last place, ``tan`` and ``asin`` to about three. Everything that feeds a
simulated state must use them; see ADR-042.
"""

import math
from typing import Final

MAX_ANGLE_RAD: Final = 1.0e5
"""Largest angle magnitude that ``sin``, ``cos`` and ``tan`` accept."""

# pi/2 in three parts. Products of the first two with a small integer are exact.
_PIO2_1: Final = 1.57079632673412561417e00
_PIO2_2: Final = 6.07710050630396597660e-11
_PIO2_2T: Final = 2.02226624879595063154e-21
_TWO_OVER_PI: Final = 6.36619772367581382433e-01
_PI_LOW: Final = 1.2246467991473531772e-16

_SIN: Final = (
    -1.66666666666666324348e-01,
    8.33333333332248946124e-03,
    -1.98412698298579493134e-04,
    2.75573137070700676789e-06,
    -2.50507602534068634195e-08,
    1.58969099521155010221e-10,
)
_COS: Final = (
    4.16666666666666019037e-02,
    -1.38888888888741095749e-03,
    2.48015872894767294178e-05,
    -2.75573143513906633035e-07,
    2.08757232129817482790e-09,
    -1.13596475577881948265e-11,
)
_ATAN: Final = (
    3.33333333333329318027e-01,
    -1.99999999998764832476e-01,
    1.42857142725034663711e-01,
    -1.11111104054623557880e-01,
    9.09088713343650656196e-02,
    -7.69187620504482999495e-02,
    6.66107313738753120669e-02,
    -5.83357013379057348645e-02,
    4.97687799461593236017e-02,
    -3.65315727442169155270e-02,
    1.62858201153657823623e-02,
)
# atan(0.5), atan(1), atan(1.5) and atan(infinity), as high and low parts.
_ATAN_HIGH: Final = (
    4.63647609000806093515e-01,
    7.85398163397448278999e-01,
    9.82793723247329054082e-01,
    1.57079632679489655800e00,
)
_ATAN_LOW: Final = (
    2.26987774529616870924e-17,
    3.06161699786838301793e-17,
    1.39033110312309984516e-17,
    6.12323399573676603587e-17,
)


def _polynomial(x: float, coefficients: tuple[float, ...]) -> float:
    value = 0.0
    for coefficient in reversed(coefficients):
        value = value * x + coefficient
    return value


def _reduce(angle_rad: float) -> tuple[int, float, float]:
    """Return the quadrant and the remainder in [-pi/4, pi/4] as a high and a low part."""
    if not abs(angle_rad) <= MAX_ANGLE_RAD:  # also rejects NaN
        raise ValueError(f"angle must be within {MAX_ANGLE_RAD:g} rad, got {angle_rad}")
    if abs(angle_rad) <= math.pi / 4:
        return 0, angle_rad, 0.0
    n = math.floor(angle_rad * _TWO_OVER_PI + 0.5)
    first = angle_rad - n * _PIO2_1
    second = n * _PIO2_2
    rest = first - second
    correction = n * _PIO2_2T - ((first - rest) - second)
    high = rest - correction
    return n % 4, high, (rest - high) - correction


def _sin_kernel(x: float, low: float) -> float:
    z = x * x
    v = z * x
    r = _polynomial(z, _SIN[1:])
    return x - ((z * (0.5 * low - v * r) - low) - v * _SIN[0])


def _cos_kernel(x: float, low: float) -> float:
    z = x * x
    r = z * _polynomial(z, _COS)
    half = 0.5 * z
    w = 1.0 - half
    return w + (((1.0 - w) - half) + (z * r - x * low))


def sin(angle_rad: float) -> float:
    """Return the sine of an angle.

    Raises:
        ValueError: If the angle is not finite or exceeds ``MAX_ANGLE_RAD``.
    """
    quadrant, x, low = _reduce(angle_rad)
    value = _cos_kernel(x, low) if quadrant % 2 else _sin_kernel(x, low)
    return -value if quadrant >= 2 else value


def cos(angle_rad: float) -> float:
    """Return the cosine of an angle.

    Raises:
        ValueError: If the angle is not finite or exceeds ``MAX_ANGLE_RAD``.
    """
    quadrant, x, low = _reduce(angle_rad)
    value = _sin_kernel(x, low) if quadrant % 2 else _cos_kernel(x, low)
    return -value if quadrant in (1, 2) else value


def tan(angle_rad: float) -> float:
    """Return the tangent of an angle.

    Raises:
        ValueError: If the angle is not finite or exceeds ``MAX_ANGLE_RAD``.
    """
    return sin(angle_rad) / cos(angle_rad)


def atan(value: float) -> float:
    """Return the arctangent of a value, in [-pi/2, pi/2]."""
    if math.isnan(value):
        return value
    x = abs(value)
    if x >= 2.0**66:
        return math.copysign(_ATAN_HIGH[3], value)
    if x < 0.4375:
        z = x * x
        return math.copysign(x - x * (z * _polynomial(z, _ATAN)), value)
    if x < 0.6875:
        part, x = 0, (2.0 * x - 1.0) / (2.0 + x)
    elif x < 1.1875:
        part, x = 1, (x - 1.0) / (x + 1.0)
    elif x < 2.4375:
        part, x = 2, (x - 1.5) / (1.0 + 1.5 * x)
    else:
        part, x = 3, -1.0 / x
    z = x * x
    tail = x * (z * _polynomial(z, _ATAN))
    return math.copysign(_ATAN_HIGH[part] - ((tail - _ATAN_LOW[part]) - x), value)


def atan2(y: float, x: float) -> float:
    """Return the angle of the point ``(x, y)``, in [-pi, pi].

    Raises:
        ValueError: If a coordinate is not finite.
    """
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(f"coordinates must be finite, got ({x}, {y})")
    if x == 0.0 and y != 0.0:
        return math.copysign(_ATAN_HIGH[3], y)
    angle = 0.0 if y == 0.0 else atan(abs(y / x))
    if math.copysign(1.0, x) < 0.0:
        angle = math.pi - (angle - _PI_LOW)
    return math.copysign(angle, y)


def asin(value: float) -> float:
    """Return the arcsine of a value.

    Raises:
        ValueError: If the value is outside [-1, 1].
    """
    if not abs(value) <= 1.0:
        raise ValueError(f"value must be within [-1, 1], got {value}")
    return atan2(value, math.sqrt((1.0 - value) * (1.0 + value)))
