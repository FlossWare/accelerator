"""Execution-observer contract (issue FlossWare/thinkpad-p1-gen8#26).

Observers publish lifecycle and timing information WITHOUT coupling metrics
or telemetry implementations to backends or schedulers.  Emitters must
isolate themselves: an observer exception is logged and dropped, never
propagated into the execution path.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from .states import ExecutionState


@dataclass(frozen=True)
class ExecutionEvent:
    """One lifecycle transition or timing fact about a request."""

    request_id: str
    from_state: ExecutionState
    to_state: ExecutionState
    ts: float = field(default_factory=time.monotonic)
    queue_wait_s: float | None = None    # set when dispatch happens
    execution_s: float | None = None     # set on terminal transitions
    backend: str | None = None           # backend that executed/will execute
    details: dict = field(default_factory=dict)


class ExecutionObserver(ABC):
    """Receives execution events; must never block or raise into emitters."""

    @abstractmethod
    def on_event(self, event: ExecutionEvent) -> None:
        """Handle one event.  Keep it fast; emitters call it synchronously."""
