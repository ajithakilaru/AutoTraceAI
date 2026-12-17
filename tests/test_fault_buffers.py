"""Tests of the time-indexed delay line behind the delay faults."""

import itertools
import math

import pytest

from autotrace_ai.faults.buffers import DelayLine

PERIOD_S = 0.1


def _feed(line: DelayLine[float], steps: int) -> list[float]:
    """Push the value ``t`` at every control step and return what is read back."""
    delivered = []
    for step in range(steps):
        time_s = step * PERIOD_S
        line.push(time_s, time_s)
        delivered.append(line.read(time_s))
    return delivered


def test_whole_multiple_delay_delivers_the_value_from_that_long_ago() -> None:
    delivered = _feed(DelayLine[float](0.3), 10)
    # Initialisation: the first value is held until the first delayed value arrives.
    assert delivered[:3] == [0.0, 0.0, 0.0]
    for step in range(3, 10):
        assert delivered[step] == pytest.approx((step - 3) * PERIOD_S)


def test_delay_that_is_not_a_multiple_rounds_up_to_the_next_push() -> None:
    delivered = _feed(DelayLine[float](0.25), 10)
    for step in range(3, 10):  # 0.25 s behaves like 0.3 s at 10 Hz
        assert delivered[step] == pytest.approx((step - 3) * PERIOD_S)


def test_delay_shorter_than_a_push_interval_delays_by_one_push() -> None:
    delivered = _feed(DelayLine[float](0.05), 5)
    assert delivered == pytest.approx([0.0, 0.0, 0.1, 0.2, 0.3])


def test_values_before_activation_pass_without_delay() -> None:
    delivered = _feed(DelayLine[float](0.3, activation_time_s=0.5), 12)
    assert delivered[:5] == pytest.approx([0.0, 0.1, 0.2, 0.3, 0.4])


def test_output_holds_the_last_value_before_activation_until_delayed_values_arrive() -> None:
    delivered = _feed(DelayLine[float](0.3, activation_time_s=0.5), 12)
    # At 0.5, 0.6 and 0.7 s nothing new has arrived: hold 0.4, never go back in time.
    assert delivered[5:8] == pytest.approx([0.4, 0.4, 0.4])
    assert delivered[8:] == pytest.approx([0.5, 0.6, 0.7, 0.8])


def test_delivered_value_never_goes_back_in_time() -> None:
    for activation_s in (0.0, 0.25, 0.5, 1.0):
        delivered = _feed(DelayLine[float](0.7, activation_time_s=activation_s), 30)
        assert all(b >= a for a, b in itertools.pairwise(delivered))


def test_reset_empties_the_line_and_starts_a_new_history() -> None:
    line = DelayLine[float](0.3)
    _feed(line, 10)
    line.reset()
    assert len(line) == 0
    with pytest.raises(LookupError, match="empty"):
        line.read(1.0)
    line.push(1.0, 42.0)
    assert line.read(1.0) == 42.0  # initialisation rule again


def test_memory_stays_bounded_by_the_delay() -> None:
    line = DelayLine[float](0.3)
    _feed(line, 1000)
    assert len(line) <= 4


def test_reads_between_pushes_are_allowed() -> None:
    line = DelayLine[float](0.2)
    line.push(0.0, 1.0)
    line.push(0.1, 2.0)
    assert line.read(0.15) == 1.0
    assert line.read(0.3) == 2.0


@pytest.mark.parametrize("delay_s", [0.0, -0.1, math.inf, math.nan])
def test_invalid_delay_is_rejected(delay_s: float) -> None:
    with pytest.raises(ValueError, match="delay_s"):
        DelayLine[float](delay_s)


@pytest.mark.parametrize("activation_s", [-1.0, math.inf, math.nan])
def test_invalid_activation_time_is_rejected(activation_s: float) -> None:
    with pytest.raises(ValueError, match="activation_time_s"):
        DelayLine[float](0.1, activation_time_s=activation_s)


def test_push_times_must_increase_strictly() -> None:
    line = DelayLine[float](0.1)
    line.push(1.0, 0.0)
    for bad_s in (1.0, 0.5):
        with pytest.raises(ValueError, match="increase strictly"):
            line.push(bad_s, 0.0)
    with pytest.raises(ValueError, match="finite"):
        line.push(math.nan, 0.0)


def test_read_times_must_not_decrease() -> None:
    line = DelayLine[float](0.1)
    line.push(0.0, 0.0)
    line.read(1.0)
    with pytest.raises(ValueError, match="must not decrease"):
        line.read(0.5)
    with pytest.raises(ValueError, match="finite"):
        line.read(math.inf)
