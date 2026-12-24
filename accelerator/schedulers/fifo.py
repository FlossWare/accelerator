"""Bounded FIFO scheduler with admission control, expiry, and
cancellation (issue #27).

The second legal :class:`~accelerator.contracts.ExecutionScheduler`, after
:class:`~accelerator.schedulers.direct.DirectScheduler`; both pass the same
conformance suite, which is what makes them interchangeable.

Semantics beyond the shared contract (contracts.md is the authority):

* **Admission** is bounded two ways: a FIFO queue of ``queue_max`` items
  (overload raises :class:`OverloadError`) and an optional per-client cap
  (``metadata['client']``) so one campaign cannot monopolize the queue.
* **Expiry is checked at dispatch, not on a timer.**  An item whose
  deadline passed while queued transitions EXPIRED when a worker pops it
  and is *never* dispatched.  Dead slots keep their queue position until
  popped -- simple, FIFO-honest, and documented.
* **Cancellation** of queued work takes effect immediately (the item is
  claimed CANCELLED where it sits; workers skip it).  Cancellation of
  running work is cooperative: only backends advertising
  ``supports_cancellation`` can be interrupted, and ``cancel()``
  truthfully returns False when they cannot.
* **FIFO first.**  Priority scheduling is a non-goal until a measured
  need exists (issue #27).
"""
from __future__ import annotations

import collections
import dataclasses
import threading
import time

from ..contracts import (ErrorKind, ExecutionError, ExecutionEvent,
                         ExecutionHandle, ExecutionScheduler, ExecutionState,
                         InferenceRequest, InferenceResult, OverloadError,
                         REQUEST_TYPES, SchedulerMetrics,
                         UnsupportedModelError, is_terminal,
                         transition_allowed)
from ._util import TERMINAL_COUNTER, emit


class BoundedFifoScheduler(ExecutionScheduler):
    """Bounded FIFO admission; ``concurrency`` workers; FIFO dispatch."""

    def __init__(self, queue_max: int = 32, concurrency: int = 1,
                 max_per_client: int | None = None,
                 observers: list | None = None):
        if queue_max < 1:
            raise ValueError('queue_max must be >= 1')
        if concurrency < 1:
            raise ValueError('concurrency must be >= 1')
        if max_per_client is not None and max_per_client < 1:
            raise ValueError('max_per_client must be >= 1 when set')
        self._queue_max = queue_max
        self._concurrency = concurrency
        self._max_per_client = max_per_client
        self._observers = list(observers or [])
        # RLock so an observer may synchronously call back metrics().
        self._lock = threading.RLock()
        self._work_available = threading.Condition(self._lock)
        self._items: collections.deque = collections.deque()
        self._per_client: collections.Counter = collections.Counter()
        self._metrics = SchedulerMetrics()
        self._stopped = False
        self._active = 0
        self._workers = [threading.Thread(target=self._worker_loop,
                                          name=f'fifo-worker-{i}',
                                          daemon=True)
                         for i in range(concurrency)]
        for w in self._workers:
            w.start()

    # -- ExecutionScheduler ----------------------------------------------------

    @property
    def observers(self) -> list:
        return list(self._observers)

    @property
    def threads(self) -> list:
        """The dispatcher worker threads (serving stacks join these on
        shutdown; they exit once stopped AND the queue is drained)."""
        return list(self._workers)

    def add_observer(self, observer) -> None:
        self._observers.append(observer)

    def submit(self, request: InferenceRequest, backend) -> ExecutionHandle:
        with self._lock:
            if self._stopped:
                raise OverloadError('scheduler is shut down')
            if not isinstance(request, REQUEST_TYPES):
                self._metrics.rejected += 1
                raise ExecutionError(
                    ErrorKind.INVALID_REQUEST,
                    f'expected a request object, got {type(request).__name__}')
            try:
                supported = backend.supports(request)
            except ExecutionError:
                # A specific admission refusal (e.g. KV-window violation).
                self._metrics.rejected += 1
                raise
            if not supported:
                caps = backend.capabilities()
                self._metrics.rejected += 1
                if request.model not in caps.models:
                    raise UnsupportedModelError(request.model, caps.backend)
                raise ExecutionError(
                    ErrorKind.INVALID_REQUEST,
                    f'backend {caps.backend!r} cannot serve this request')

            client = request.metadata.get('client')
            if (self._max_per_client is not None and client is not None
                    and self._per_client[client] >= self._max_per_client):
                self._metrics.rejected += 1
                raise OverloadError(
                    f'per-client limit reached for {client!r} '
                    f'({self._max_per_client} queued)')

            if len(self._items) >= self._queue_max:
                self._metrics.rejected += 1
                raise OverloadError(
                    f'queue full ({len(self._items)}/{self._queue_max})')

            handle = _FifoHandle(request, backend, self)
            handle._enqueued = time.monotonic()
            self._transition(handle, ExecutionState.ACCEPTED)
            self._items.append((request, backend, handle))
            if client is not None:
                self._per_client[client] += 1
            self._metrics.submitted += 1
            self._metrics.queued_now = len(self._items)
            self._transition(handle, ExecutionState.QUEUED)
            self._work_available.notify_all()
        return handle

    def metrics(self) -> SchedulerMetrics:
        with self._lock:
            snap = SchedulerMetrics(**vars(self._metrics))
            snap.active_now = self._active
        return snap

    def shutdown(self, drain_timeout: float = 0.0) -> int:
        """Cancel queued-not-started work; let running work finish.

        Returns the number of queued requests cancelled.  Idempotent.
        Running work is never killed -- after *drain_timeout* the caller
        may stop waiting, but daemon workers still finish their item.
        """
        with self._lock:
            was_stopped = self._stopped
            self._stopped = True
            pending = list(self._items)
            self._items.clear()
            self._per_client.clear()
            self._metrics.queued_now = 0
            self._work_available.notify_all()
        if was_stopped:
            return 0
        cancelled = 0
        for _request, _backend, handle in pending:
            if handle._claim(ExecutionState.CANCELLED):
                cancelled += 1
        # Give running work up to drain_timeout to finish.
        deadline = time.monotonic() + max(0.0, drain_timeout)
        while True:
            with self._lock:
                if self._active == 0:
                    break
            if time.monotonic() >= deadline:
                break
            time.sleep(0.002)
        return cancelled

    # -- worker machinery --------------------------------------------------------

    def _worker_loop(self) -> None:
        while True:
            with self._work_available:
                while not self._items and not self._stopped:
                    self._work_available.wait(0.05)
                if self._stopped and not self._items:
                    return
                request, backend, handle = self._items.popleft()
                client = request.metadata.get('client')
                if client is not None:
                    self._per_client[client] -= 1
                    if self._per_client[client] <= 0:
                        del self._per_client[client]
                self._metrics.queued_now = len(self._items)
                self._active += 1
            try:
                self._run_item(request, backend, handle)
            finally:
                with self._lock:
                    self._active -= 1
                    self._work_available.notify_all()

    def _run_item(self, request: InferenceRequest, backend,
                  handle: '_FifoHandle') -> None:
        queue_wait_s = time.monotonic() - handle._enqueued
        # Dead items (cancelled while queued) are skipped, never dispatched.
        if handle.state() is not ExecutionState.QUEUED:
            return
        # Deadline spans queue wait: expired here means never dispatched.
        if request.expired():
            handle._claim(ExecutionState.EXPIRED)
            return
        if not handle._claim(ExecutionState.RUNNING,
                             queue_wait_s=round(queue_wait_s, 6),
                             backend=backend.name):
            return  # cancelled between the checks above and the claim
        try:
            result = backend.execute(request)
        except ExecutionError as e:
            handle._error = e
            handle._claim(ExecutionState.FAILED, backend=backend.name)
            return
        except Exception as e:  # noqa: BLE001 - backend contract breach -> FAILED
            handle._error = ExecutionError(
                ErrorKind.BACKEND_FAILURE, f'{type(e).__name__}: {e}')
            handle._claim(ExecutionState.FAILED, backend=backend.name)
            return
        # The backend owns execution_s; the scheduler adds the queue budget.
        handle._result = dataclasses.replace(
            result, queue_wait_s=round(queue_wait_s, 6))
        handle._claim(ExecutionState.COMPLETED, backend=backend.name)

    def _on_transition(self, handle: '_FifoHandle',
                       from_state: ExecutionState,
                       to_state: ExecutionState, **event_extra) -> None:
        """Metrics + observer fan-out for an accomplished state change.

        Called by handles after they moved; the RLock tolerates observers
        calling back into metrics() synchronously.
        """
        if not transition_allowed(from_state, to_state):
            raise RuntimeError(f'illegal transition {from_state.value} '
                               f'-> {to_state.value}')
        with self._lock:
            counter = TERMINAL_COUNTER.get(to_state)
            if counter is not None:
                setattr(self._metrics, counter,
                        getattr(self._metrics, counter) + 1)
            if to_state is ExecutionState.QUEUED:
                self._metrics.queued_now = len(self._items)
        emit(self._observers,
             ExecutionEvent(request_id=handle.request_id,
                            from_state=from_state, to_state=to_state,
                            **event_extra))

    # submit() calls this for ACCEPTED/QUEUED before the handle escapes.
    def _transition(self, handle: '_FifoHandle',
                    to_state: ExecutionState) -> None:
        from_state = handle._state
        handle._state = to_state
        self._on_transition(handle, from_state, to_state)


class _FifoHandle(ExecutionHandle):
    """Caller-side handle; claims make every transition race-safe."""

    def __init__(self, request: InferenceRequest, backend, owner):
        self._request = request
        self._backend = backend
        self._owner = owner
        self._state = ExecutionState.SUBMITTED
        self._result: InferenceResult | None = None
        self._error: ExecutionError | None = None
        self._done = threading.Event()
        self._lock = threading.RLock()
        self._enqueued = 0.0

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
        with self._lock:
            state = self._state
        if is_terminal(state):
            return False
        if state in (ExecutionState.SUBMITTED, ExecutionState.ACCEPTED,
                     ExecutionState.QUEUED):
            return self._claim(ExecutionState.CANCELLED)
        # RUNNING: cooperative only -- report the truth when it cannot be
        # interrupted (the request will complete or fail normally).
        caps = self._backend.capabilities()
        if caps.supports_cancellation and self._backend.cancel(self.request_id):
            return self._claim(ExecutionState.CANCELLED)
        return False

    # -- internals ---------------------------------------------------------------

    def _claim(self, to_state: ExecutionState, **event_extra) -> bool:
        """Atomically move to *to_state*; False when someone else moved first.

        The move happens under the handle lock; metrics/observer fan-out
        runs after it is released, so no lock-order inversion with the
        scheduler lock exists.
        """
        with self._lock:
            from_state = self._state
            if not transition_allowed(from_state, to_state):
                return False
            self._state = to_state
            if is_terminal(to_state):
                self._done.set()
        self._owner._on_transition(self, from_state, to_state, **event_extra)
        return True
