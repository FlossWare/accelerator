"""Scheduler implementation helpers shared by direct and FIFO schedulers."""
from __future__ import annotations

from ..contracts import ExecutionEvent
from ..contracts.states import ExecutionState

#: Metric tallies per terminal state.
TERMINAL_COUNTER = {
    ExecutionState.COMPLETED: 'completed',
    ExecutionState.FAILED: 'failed',
    ExecutionState.CANCELLED: 'cancelled',
    ExecutionState.EXPIRED: 'expired',
    ExecutionState.REJECTED: 'rejected',
}


def emit(observers: list, event: ExecutionEvent) -> None:
    """Fan an event out to *observers*, isolating every exception.

    Observers must never be able to break execution (contracts.md).
    """
    for obs in observers:
        try:
            obs.on_event(event)
        except Exception:  # noqa: BLE001 - observers must not break execution
            pass
