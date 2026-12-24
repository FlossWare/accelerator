"""Execution scheduler and execution-handle contracts
(issues FlossWare/thinkpad-p1-gen8#26, #27).

The scheduler owns admission, ordering, and dispatch.  It is independent of
the selected inference backend -- a backend must not need to know which
scheduler submitted its work, and a scheduler must not depend on
OpenVINO/Vulkan/Ollama-specific APIs.

Routing (choosing *which* backend) is NOT a scheduler responsibility.  The
caller routes and passes the chosen backend to :meth:`submit`; an explicit
fallback policy therefore stays visible to the caller, and the scheduler can
never silently re-route a request to a different backend or device.

Contract obligations for every scheduler implementation:

* **Bounded admission.**  Overload raises :class:`OverloadError` at submit
  time.  Queues never grow without bound and never drop work silently.
* **Deadlines span the queue.**  A request whose deadline expires while
  queued transitions to EXPIRED and is never dispatched -- a caller timeout
  can never make queued work execute unexpectedly afterwards.
* **Cancellation before dispatch is absolute.**  A cancelled queued job is
  never dispatched.  Cancellation of running work is cooperative: the
  scheduler asks the backend if it supports it and reports the truth when it
  cannot interrupt.
* **Terminal states are final.**  Once COMPLETED/REJECTED/CANCELLED/
  EXPIRED/FAILED is reported, no further transition may occur.
* **No cross-backend rescue.**  A scheduler never re-submits failed work to
  another backend.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from .model import ExecutionError, InferenceRequest, InferenceResult
from .states import ExecutionState


@dataclass
class SchedulerMetrics:
    """Counters and gauges every scheduler must report (issue #27).

    Metrics distinguish queued, active, completed, failed, expired,
    cancelled, and rejected work.  ``rejected`` counts admission refusals;
    ``expired`` counts deadline expiries (which are the scheduler's fault
    only insofar as queue wait consumed the budget).
    """

    submitted: int = 0
    rejected: int = 0
    completed: int = 0
    failed: int = 0
    cancelled: int = 0
    expired: int = 0
    #: Gauges (instantaneous, not counters):
    queued_now: int = 0
    active_now: int = 0

    def snapshot(self) -> dict:
        """A plain-copy view for observability endpoints."""
        return dict(vars(self))


class ExecutionHandle(ABC):
    """Caller-side view of one submitted request."""

    @property
    @abstractmethod
    def request_id(self) -> str:
        """Identity of the underlying request."""

    @abstractmethod
    def state(self) -> ExecutionState:
        """Current lifecycle state (never a state after a terminal one)."""

    @abstractmethod
    def wait(self, timeout: float | None = None) -> bool:
        """Block until terminal or *timeout* seconds pass.

        Returns True when the request reached a terminal state, False on
        timeout.  Must be safe to call from multiple threads.
        """

    @abstractmethod
    def result(self) -> InferenceResult:
        """The completed result.

        Raises:
            ExecutionError(TIMEOUT): the request is not terminal yet.
            ExecutionError: carrying the original kind when the request
                FAILED; ``CancelledError``-style semantics are surfaced as
                state CANCELLED plus this raise for callers that need it.
        """

    @abstractmethod
    def cancel(self) -> bool:
        """Request cancellation.

        Returns True if this call cancelled the request (it had not started,
        or the backend interrupted it).  Returns False when the request was
        already terminal or is running on a backend that cannot interrupt --
        the request will then complete or fail normally.
        """


class ExecutionScheduler(ABC):
    """Admits and dispatches work according to a policy."""

    @abstractmethod
    def submit(self, request: InferenceRequest, backend) -> ExecutionHandle:
        """Admit *request* for execution on *backend*.

        Raises:
            OverloadError: admission refused (bounded queue/concurrency);
                retryable.
            UnsupportedModelError: the backend cannot serve the model.
            ExecutionError(INVALID_REQUEST): malformed request.
        """

    @abstractmethod
    def metrics(self) -> SchedulerMetrics:
        """Current counters/gauges; a snapshot, not a live object."""

    def shutdown(self, drain_timeout: float = 0.0) -> int:
        """Cancel queued-not-started work and stop dispatching.

        Default: immediate cancellation of queued work (they transition to
        CANCELLED and are never dispatched); running work is allowed to
        finish up to *drain_timeout*.  Returns the number of queued requests
        cancelled.  Idempotent.  Subclasses with worker resources override.
        """
        return 0

    @property
    @abstractmethod
    def observers(self) -> list:
        """Registered :class:`~accelerator.contracts.observer.ExecutionObserver` hooks."""
