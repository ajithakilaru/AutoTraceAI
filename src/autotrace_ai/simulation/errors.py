"""Errors raised by simulation components."""


class SimulationError(RuntimeError):
    """The simulator failed or was used incorrectly.

    Raised instead of returning partial or substitute data: a run either produces
    states that came from the simulator, or it fails with this error.
    """
