"""Time-indexed delay line, the buffer behind the two delay faults (F01 and F03).

Semantics, for a delay ``d`` that starts at activation time ``t_a``:

* A value pushed at time ``s`` *arrives* at ``s`` if ``s < t_a``, otherwise at ``s + d``.
  Values pushed before activation were delivered before the latency existed.
* Reading at time ``t`` returns the newest value that has arrived by ``t``. A delay
  that is not a whole multiple of the push interval therefore rounds up to the next
  push, as a sample-and-hold receiver would.
* At activation the output holds the last value pushed before ``t_a`` until the first
  delayed value arrives at ``t_a + d``. The delivered value never goes back in time.
* Initialisation: if nothing has arrived yet, which happens only when ``t_a`` is at or
  before the first push, the oldest value is delivered, as if the channel had carried
  it before the run started.
* :meth:`DelayLine.reset` empties the line. A reset line delivers nothing until a
  value is pushed.

Times must increase strictly from push to push, and reads must not go back in time.
"""

import math
from collections import deque
from typing import Final, Generic, TypeVar

T = TypeVar("T")

TIME_TOLERANCE_S: Final = 1e-9
"""Tolerance for comparing simulation times, which are sums of floating-point steps."""


class DelayLine(Generic[T]):
    """A first-in, first-out buffer that delivers values ``delay_s`` after they were pushed.

    Args:
        delay_s: Latency, positive and finite.
        activation_time_s: Time from which values are delayed. Values pushed earlier
            arrive immediately.

    Raises:
        ValueError: If ``delay_s`` is not positive and finite, or the activation time
            is negative or not finite.
    """

    def __init__(self, delay_s: float, activation_time_s: float = 0.0) -> None:
        if not (math.isfinite(delay_s) and delay_s > 0.0):
            raise ValueError("delay_s must be positive and finite")
        if not (math.isfinite(activation_time_s) and activation_time_s >= 0.0):
            raise ValueError("activation_time_s must be non-negative and finite")
        self._delay_s = delay_s
        self._activation_time_s = activation_time_s
        # (push time, arrival time, value), oldest first. Arrival times never decrease.
        self._entries: deque[tuple[float, float, T]] = deque()
        self._last_read_s = -math.inf

    @property
    def delay_s(self) -> float:
        """The configured latency."""
        return self._delay_s

    def __len__(self) -> int:
        return len(self._entries)

    def reset(self) -> None:
        """Remove every value. The next push starts a new history."""
        self._entries.clear()
        self._last_read_s = -math.inf

    def push(self, time_s: float, value: T) -> None:
        """Add ``value``, measured at ``time_s``.

        Raises:
            ValueError: If ``time_s`` is not finite or not later than the previous push.
        """
        if not math.isfinite(time_s):
            raise ValueError("time_s must be finite")
        if self._entries and time_s <= self._entries[-1][0] + TIME_TOLERANCE_S:
            raise ValueError("push times must increase strictly")
        delayed = time_s >= self._activation_time_s - TIME_TOLERANCE_S
        arrival_s = time_s + self._delay_s if delayed else time_s
        self._entries.append((time_s, arrival_s, value))

    def read(self, time_s: float) -> T:
        """Return the value delivered at ``time_s``.

        Values that can no longer be delivered are discarded, so memory stays bounded
        by the number of pushes within one delay.

        Raises:
            ValueError: If ``time_s`` is not finite or earlier than the previous read.
            LookupError: If the line is empty.
        """
        if not math.isfinite(time_s):
            raise ValueError("time_s must be finite")
        if time_s < self._last_read_s - TIME_TOLERANCE_S:
            raise ValueError("read times must not decrease")
        if not self._entries:
            raise LookupError("the delay line is empty; push a value first")
        self._last_read_s = time_s
        # Drop entries superseded by a newer entry that has also arrived.
        while len(self._entries) > 1 and self._entries[1][1] <= time_s + TIME_TOLERANCE_S:
            self._entries.popleft()
        # The front entry is now the newest arrived value, or, if nothing has arrived,
        # the oldest value: the initialisation rule.
        return self._entries[0][2]
