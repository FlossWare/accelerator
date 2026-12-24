"""Direct scheduler -- execute immediately, no queue (issue #27).

The simplest legal :class:`~accelerator.contracts.ExecutionScheduler`:
``submit`` runs the backend inline (state path SUBMITTED -> RUNNING ->
terminal), so there is no queue to bound and nothing to expire.  It exists
for simple deployments and as the executable definition of the contract --
the bounded FIFO scheduler (issue #27) must pass the same conformance suite
this one passes.

The scheduler never chooses backends and never falls back: the caller passes
the routed backend to ``submit`` and any failure surfaces to the caller.
"""
from __future__ import annotations

import threading
import time

from ..contracts import (ErrorKind, ExecutionError, ExecutionEvent,
                         ExecutionHandle, ExecutionScheduler, ExecutionState,
                         InferenceRequest, InferenceResult, OverloadError,
                         REQUEST_TYPES, SchedulerMetrics,
                         UnsupportedModelError, is_terminal,
                         transition_allowed)
from ..contracts.observer import ExecutionObserver

#: Metric tallies per terminal state.
_TERMINAL_COUNTER = {
    ExecutionState.COMPLETED: 'completed',
    ExecutionState.FAILED: 'failed',
    ExecutionState.CANCELLED: 'cancelled',
    ExecutionState.EXPIRED: 'expired',
    ExecutionState.REJECTED: 'rejected',
}


class DirectScheduler(ExecutionScheduler):
    """Immediate inline execution."""

    def __init__(self, observers: list | None = None):
        self._metrics = SchedulerMetrics()
        self._observers = list(observers or [])
        self._lock = threading.Lock()
        self._stopped = False

    # -- ExecutionScheduler --------------------------------------------------

    @property
    def observers(self) -> list:
        return list(self._observers)

    def add_observer(self, observer: ExecutionObserver) -> None:
        """Register an observer; events already emitted are not replayed."""
        self._observers.append(observer)

    def submit(self, request: InferenceRequest, backend) -> ExecutionHandle:
        if self._stopped:
            raise OverloadError('scheduler is shut down')
        if not isinstance(request, REQUEST_TYPES):
            self._tally_rejected()
            raise ExecutionError(ErrorKind.INVALID_REQUEST,
                                 f'expected a request object, got '
                                 f'{type(request).__name__}')
        try:
            supported = backend.supports(request)
        except ExecutionError:
            # A specific admission refusal (e.g. KV-window violation).
            self._tally_rejected()
            raise
        if not supported:
            caps = backend.capabilities()
            self._tally_rejected()
            if request.model not in caps.models:
                raise UnsupportedModelError(request.model, caps.backend)
            raise ExecutionError(ErrorKind.INVALID_REQUEST,
                                 f'backend {caps.backend!r} cannot serve this request')

        handle = _DirectHandle(request, backend, self._on_transition)
        with self._lock:
            self._metrics.submitted += 1
            self._metrics.active_now += 1
        try:
            handle._run()
        finally:
            with self._lock:
                self._metrics.active_now -= 1
        return handle

    def metrics(self) -> SchedulerMetrics:
        """Snapshot copy; callers may treat it as immutable."""
        with self._lock:
            return SchedulerMetrics(**vars(self._metrics))

    def shutdown(self, drain_timeout: float = 0.0) -> int:
        """Nothing is ever queued, so there is nothing to cancel."""
        self._stopped = True
        return 0

    # -- internals -------------------------------------------------------------

    def _tally_rejected(self) -> None:
        with self._lock:
            self._metrics.rejected += 1

    def _on_transition(self, handle: '_DirectHandle',
                       from_state: ExecutionState, to_state: ExecutionState,
                       **event_extra) -> None:
        """Metrics + observer fan-out for one state change.

        Called by the handle after it has already moved, so metrics and
        events describe an accomplished fact, never an intention.
        """
        if not transition_allowed(from_state, to_state):
            raise RuntimeError(f'illegal transition {from_state.value} '
                               f'-> {to_state.value}')
        with self._lock:
            counter = _TERMINAL_COUNTER.get(to_state)
            if counter is not None:
                setattr(self._metrics, counter,
                        getattr(self._metrics, counter) + 1)
        event = ExecutionEvent(request_id=handle.request_id,
                               from_state=from_state, to_state=to_state,
                               **event_extra)
        for obs in self._observers:
            try:
                obs.on_event(event)
            except Exception:  # noqa: BLE001 - observers must not break execution
                pass


class _DirectHandle(ExecutionHandle):
    """Handle whose work has already run by the time the caller sees it."""

    def __init__(self, request: InferenceRequest, backend, on_transition):
        self._request = request
        self._backend = backend
        self._on_transition = on_transition
        self._state = ExecutionState.SUBMITTED
        self._result: InferenceResult | None = None
        self._error: ExecutionError | None = None
        self._done = threading.Event()

    @property
    def request_id(self) -> str:
        return self._request.request_id

    def state(self) -> ExecutionState:
        return self._state

    def wait(self, timeout: float | None = None) -> bool:
        return self._done.wait(timeout)

    def result(self) -> InferenceResult:
        if self._state is ExecutionState.COMPLETED:
            assert self._result is not None
            return self._result
        if self._state is ExecutionState.FAILED:
            assert self._error is not None
            raise self._error
        if is_terminal(self._state):
            kind = self._error.kind if self._error else ErrorKind.INVALID_REQUEST
            raise ExecutionError(kind,
                                 f'request {self.request_id} ended in '
                                 f'{self._state.value}')
        raise TimeoutError(f'request {self.request_id} is still '
                           f'{self._state.value}')

    def cancel(self) -> bool:
        """Work ran inline during submit(); by the time the caller holds
        this handle the request is terminal.  Truthful answer: nothing to
        cancel."""
        return False

    # -- internals -------------------------------------------------------------

    def _move(self, to_state: ExecutionState, **event_extra) -> None:
        """Move to *to_state* and notify the scheduler (metrics + events)."""
        from_state = self._state
        self._state = to_state
        if is_terminal(to_state):
            self._done.set()
        self._on_transition(self, from_state, to_state, **event_extra)

    def _run(self) -> None:
        self._move(ExecutionState.RUNNING, backend=self._backend.name)
        try:
            t0 = time.monotonic()
            self._result = self._backend.execute(self._request)
        except ExecutionError as e:
            self._error = e
            self._move(ExecutionState.FAILED, backend=self._backend.name)
            return
        except Exception as e:  # noqa: BLE001 - backend contract breach -> FAILED
            self._error = ExecutionError(
                ErrorKind.BACKEND_FAILURE, f'{type(e).__name__}: {e}')
            self._move(ExecutionState.FAILED, backend=self._backend.name)
            return
        execution_s = time.monotonic() - t0
        self._move(ExecutionState.COMPLETED, backend=self._backend.name,
                   execution_s=round(execution_s, 6))
