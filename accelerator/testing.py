"""Shared conformance suites for backend and scheduler implementations
(issues #26-#30).

Shipped *in the package* so sibling repos run the exact same suites against
their real implementations::

    from accelerator.testing import BackendConformanceMixin

    class MyBackendConformance(BackendConformanceMixin, unittest.TestCase):
        def make_backend(self): return MyBackend(...)

    class MySchedulerConformance(QueuedSchedulerConformanceMixin,
                                  unittest.TestCase):
        def make_scheduler(self, observers=None): return MyScheduler(...)

The suites encode the contract rules that are easy to violate silently:
truthful results, no silent fallback, failure isolation, terminal-state
finality, never-dispatched expired/cancelled work, bounded admission, and
observer isolation.  ``accelerator``'s own test suite runs them against the
fakes and the reference schedulers; hardware backends run them against
stub pipelines in CI and against real runtimes on the machine.
"""
from __future__ import annotations

import threading
import time
import unittest
import uuid

from . import (ErrorKind, ExecutionError, ExecutionEvent, ExecutionHandle,
               ExecutionScheduler, ExecutionState, ExecutionState as ES,
               FinishReason, InferenceBackend, InferenceRequest,
               InferenceResult, OverloadError, UnsupportedModelError,
               is_terminal)
from .contracts.embeddings import EmbeddingBackend, EmbeddingRequest
from .contracts.observer import ExecutionObserver

__all__ = ['BackendConformanceMixin', 'SchedulerConformanceMixin',
           'QueuedSchedulerConformanceMixin', 'RecordingObserver',
           'build_request', 'EmbeddingBackendConformanceMixin']


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def build_request(backend: InferenceBackend, **overrides) -> InferenceRequest:
    """A request the *backend* should be able to serve."""
    base = dict(request_id=f'req-{uuid.uuid4().hex[:8]}',
                model=next(iter(backend.capabilities().models)),
                prompt='hello', max_new_tokens=4)
    base.update(overrides)
    return InferenceRequest(**base)


class RecordingObserver(ExecutionObserver):
    """Thread-safe event recorder for observer assertions."""

    def __init__(self):
        self.events: list[ExecutionEvent] = []
        self._lock = threading.Lock()

    def on_event(self, event: ExecutionEvent) -> None:
        with self._lock:
            self.events.append(event)

    def transitions(self):
        return [(e.from_state, e.to_state) for e in self.events]


# ---------------------------------------------------------------------------
# Backend conformance
# ---------------------------------------------------------------------------

class BackendConformanceMixin:
    """Contract tests parameterized by ``make_backend()``.

    Subclasses implement ``make_backend`` returning a FRESH backend with
    default behaviour.  Tests that need a behaviour knob
    (``fail_on_prompt``, ``device_ready``) skip when the implementation
    does not provide it; hardware backends provide equivalent knobs in
    their own fixtures.
    """

    def make_backend(self) -> InferenceBackend:
        raise NotImplementedError

    def make_valid_request(self, backend, **overrides) -> InferenceRequest:
        return build_request(backend, **overrides)

    # -- truthful results ------------------------------------------------------

    def test_result_reports_actual_backend_and_device(self):
        backend = self.make_backend()
        caps = backend.capabilities()
        result = backend.execute(self.make_valid_request(backend))
        self.assertEqual(result.backend, caps.backend)
        # The device reported must be one the backend declares.
        self.assertIn(result.device, caps.devices | {'any'})

    def test_generated_tokens_is_a_real_count(self):
        backend = self.make_backend()
        result = backend.execute(self.make_valid_request(backend))
        self.assertIsInstance(result.generated_tokens, int)
        if result.text:
            # Non-empty text tokenizes to at least one token; a
            # len(text)//4 style estimate can return 0 here.
            self.assertGreaterEqual(result.generated_tokens, 1)

    def test_finish_reason_is_reported(self):
        backend = self.make_backend()
        result = backend.execute(self.make_valid_request(backend))
        self.assertIsInstance(result.finish_reason, FinishReason)

    def test_request_id_round_trips(self):
        backend = self.make_backend()
        req = self.make_valid_request(backend)
        self.assertEqual(backend.execute(req).request_id, req.request_id)

    def test_no_silent_fallback_when_device_unavailable(self):
        """The no-fallback rule: an unavailable device must raise, never
        execute elsewhere.  Backends without an unavailability knob
        override this with their hardware-specific failure mode."""
        backend = self.make_backend()
        if not hasattr(backend, 'device_ready'):
            self.skipTest('backend has no unavailability knob')
        backend.device_ready = False
        with self.assertRaises(ExecutionError) as ctx:
            backend.execute(self.make_valid_request(backend))
        self.assertEqual(ctx.exception.kind, ErrorKind.DEVICE_UNAVAILABLE)

    # -- admission -------------------------------------------------------------

    def test_unsupported_model_raises_without_executing(self):
        backend = self.make_backend()
        before = getattr(backend, 'execution_count', None)
        bad = InferenceRequest(request_id='req-unsupported',
                               model='no-such-model',
                               prompt='x', max_new_tokens=1)
        with self.assertRaises(UnsupportedModelError):
            backend.execute(bad)
        if before is not None:
            self.assertEqual(backend.execution_count, before)

    def test_supports_agrees_with_capabilities(self):
        backend = self.make_backend()
        caps = backend.capabilities()
        self.assertIsInstance(caps.models, frozenset)
        self.assertIsInstance(caps.devices, frozenset)
        self.assertTrue(backend.supports(self.make_valid_request(backend)))
        self.assertFalse(backend.supports(
            InferenceRequest(request_id='req-y', model='no-such-model',
                             prompt='x', max_new_tokens=1)))

    # -- failure isolation -------------------------------------------------------

    def test_backend_failure_does_not_break_next_request(self):
        backend = self.make_backend()
        if not hasattr(backend, 'fail_on_prompt'):
            self.skipTest('backend has no failure-injection knob')
        backend.fail_on_prompt = 'BOOM'
        with self.assertRaises(ExecutionError) as ctx:
            backend.execute(self.make_valid_request(backend,
                                                    prompt='please BOOM now'))
        self.assertEqual(ctx.exception.kind, ErrorKind.BACKEND_FAILURE)
        # The backend must still serve the next request.
        ok = backend.execute(self.make_valid_request(backend, prompt='fine'))
        self.assertEqual(ok.finish_reason, FinishReason.END_TURN)


# ---------------------------------------------------------------------------
# Scheduler conformance
# ---------------------------------------------------------------------------

class SchedulerConformanceMixin:
    """Contract tests parameterized by ``make_scheduler()``.

    Subclasses implement ``make_scheduler(observers=None)`` returning a
    FRESH scheduler.  ``submit_and_wait`` submits and waits so async (FIFO)
    and inline (direct) implementations behave identically to callers.
    """

    def make_scheduler(self, observers=None) -> ExecutionScheduler:
        raise NotImplementedError

    def make_backend(self) -> InferenceBackend:
        from .fakes import FakeBackend
        return FakeBackend()

    def make_request(self, backend=None, **overrides) -> InferenceRequest:
        return build_request(backend if backend is not None
                             else self.make_backend(), **overrides)

    def submit_and_wait(self, sched, backend, request, timeout=10.0):
        handle = sched.submit(request, backend)
        self.assertIsInstance(handle, ExecutionHandle)
        self.assertTrue(handle.wait(timeout), 'request never reached terminal')
        return handle

    # -- happy path ------------------------------------------------------------

    def test_completed_request_reports_truthful_result(self):
        sched = self.make_scheduler()
        backend = self.make_backend()
        handle = self.submit_and_wait(sched, backend, self.make_request(backend))
        self.assertIs(handle.state(), ES.COMPLETED)
        result = handle.result()
        self.assertEqual(result.backend, backend.name)
        self.assertEqual(result.device, next(iter(backend.capabilities().devices)))
        self.assertEqual(result.request_id, handle.request_id)
        self.assertGreaterEqual(result.generated_tokens, 1)

    def test_state_never_moves_after_terminal(self):
        sched = self.make_scheduler()
        handle = self.submit_and_wait(sched, self.make_backend(),
                                      self.make_request())
        terminal = handle.state()
        self.assertTrue(is_terminal(terminal))
        time.sleep(0.01)
        self.assertEqual(handle.state(), terminal)

    def test_wait_returns_true_for_terminal_handle(self):
        sched = self.make_scheduler()
        handle = self.submit_and_wait(sched, self.make_backend(),
                                      self.make_request())
        self.assertTrue(handle.wait(0))

    # -- admission ----------------------------------------------------------------

    def test_unsupported_model_rejected_at_submit(self):
        sched = self.make_scheduler()
        with self.assertRaises(UnsupportedModelError):
            sched.submit(self.make_request(model='no-such-model'),
                         self.make_backend())
        m = sched.metrics()
        self.assertEqual(m.rejected, 1)

    def test_non_request_argument_rejected(self):
        sched = self.make_scheduler()
        with self.assertRaises(ExecutionError) as ctx:
            sched.submit('not a request', self.make_backend())
        self.assertEqual(ctx.exception.kind, ErrorKind.INVALID_REQUEST)

    def test_supports_raising_specific_reason_counts_as_rejected(self):
        """A backend may raise a specific admission refusal from
        supports(); the scheduler must preserve the reason and count it."""
        from .fakes import FakeBackend

        class PickyBackend(FakeBackend):
            def supports(self, request):
                if request.prompt == 'way too long':
                    raise ExecutionError(
                        ErrorKind.INVALID_REQUEST,
                        'prompt exceeds the NPUW KV window (64+64)')
                return super().supports(request)

        sched = self.make_scheduler()
        with self.assertRaises(ExecutionError) as ctx:
            sched.submit(self.make_request(prompt='way too long'),
                         PickyBackend())
        self.assertIn('KV window', str(ctx.exception))
        self.assertEqual(sched.metrics().rejected, 1)

    # -- failure propagation ---------------------------------------------------------

    def test_backend_failure_surfaces_as_failed_state(self):
        sched = self.make_scheduler()
        backend = self.make_backend()
        backend.fail_on_prompt = 'BOOM'
        handle = self.submit_and_wait(sched, backend,
                                      self.make_request(backend, prompt='BOOM'))
        self.assertIs(handle.state(), ES.FAILED)
        with self.assertRaises(ExecutionError) as ctx:
            handle.result()
        self.assertEqual(ctx.exception.kind, ErrorKind.BACKEND_FAILURE)
        m = sched.metrics()
        self.assertEqual(m.failed, 1)
        # The next request through the same scheduler still works.
        handle2 = self.submit_and_wait(sched, backend,
                                       self.make_request(backend, prompt='fine'))
        self.assertIs(handle2.state(), ES.COMPLETED)

    # -- metrics ------------------------------------------------------------------

    def test_metrics_distinguish_outcomes(self):
        sched = self.make_scheduler()
        backend = self.make_backend()
        backend.fail_on_prompt = 'BOOM'
        self.submit_and_wait(sched, backend, self.make_request(backend, prompt='ok'))
        self.submit_and_wait(sched, backend, self.make_request(backend, prompt='BOOM'))
        m = sched.metrics()
        self.assertEqual(m.submitted, 2)
        self.assertEqual(m.completed, 1)
        self.assertEqual(m.failed, 1)
        self.assertEqual(m.queued_now, 0)
        self.assertEqual(m.active_now, 0)

    def test_metrics_snapshot_is_a_copy(self):
        sched = self.make_scheduler()
        self.submit_and_wait(sched, self.make_backend(), self.make_request())
        snap = sched.metrics()
        snap.completed = 999
        self.assertEqual(sched.metrics().completed, 1)

    # -- observers ----------------------------------------------------------------

    def test_observer_receives_terminal_transition(self):
        obs = RecordingObserver()
        sched = self.make_scheduler(observers=[obs])
        self.submit_and_wait(sched, self.make_backend(), self.make_request())
        terminals = [t for (_, t) in obs.transitions()]
        self.assertIn(ES.COMPLETED, terminals)

    def test_observer_exception_does_not_break_execution(self):
        class BadObserver(ExecutionObserver):
            def on_event(self, event):
                raise RuntimeError('observer bug')

        sched = self.make_scheduler(observers=[BadObserver()])
        handle = self.submit_and_wait(sched, self.make_backend(),
                                      self.make_request())
        self.assertIs(handle.state(), ES.COMPLETED)

    # -- shutdown -----------------------------------------------------------------

    def test_shutdown_is_idempotent(self):
        sched = self.make_scheduler()
        sched.shutdown()
        self.assertEqual(sched.shutdown(), 0)


class QueuedSchedulerConformanceMixin(SchedulerConformanceMixin):
    """Additional contract tests for schedulers that queue (issue #27).

    Direct execution has no queue, so expiry-in-queue, cancellation-in-queue,
    bounded admission, and per-client caps only apply here.  A queued
    scheduler that fails any of these is not interchangeable.
    """

    # -- hook for capped construction ---------------------------------------------

    def make_capped_scheduler(self, queue_max: int,
                              max_per_client: int | None):
        """A fresh scheduler with *known* admission bounds (tests override)."""
        raise NotImplementedError

    def _wait_for_state(self, handle, state, timeout=5.0):
        deadline = time.monotonic() + timeout
        while handle.state() is not state and time.monotonic() < deadline:
            time.sleep(0.002)
        self.assertIs(handle.state(), state)

    # -- expiry ---------------------------------------------------------------

    def test_expired_queued_jobs_are_never_dispatched(self):
        sched = self.make_scheduler()
        backend = self.make_backend()
        backend.execute_delay_s = 0.2
        first = sched.submit(self.make_request(backend, prompt='slow'), backend)
        self._wait_for_state(first, ES.RUNNING)
        # Deadline is in the past by the time the worker gets to it.
        second = sched.submit(
            self.make_request(backend, prompt='dead',
                              deadline=time.monotonic() + 0.05), backend)
        self.assertTrue(second.wait(5), 'expired request never reached terminal')
        self.assertIs(second.state(), ES.EXPIRED)
        self.assertTrue(first.wait(5))
        self.assertIs(first.state(), ES.COMPLETED)
        # The expired request must never have reached the backend.
        self.assertEqual(backend.execution_count, 1)

    def test_deadline_spans_queue_wait(self):
        """A deadline that survives submission but dies in the queue must
        expire the request, never dispatch it late."""
        sched = self.make_scheduler()
        backend = self.make_backend()
        backend.execute_delay_s = 0.2
        first = sched.submit(self.make_request(backend, prompt='slow'), backend)
        self._wait_for_state(first, ES.RUNNING)
        second = sched.submit(
            self.make_request(backend, prompt='queued-behind-slow',
                              deadline=time.monotonic() + 0.1), backend)
        self.assertTrue(second.wait(5))
        self.assertIs(second.state(), ES.EXPIRED)
        self.assertTrue(first.wait(5))
        self.assertEqual(backend.execution_count, 1)

    # -- cancellation -----------------------------------------------------------

    def test_cancelled_queued_jobs_are_never_dispatched(self):
        sched = self.make_scheduler()
        backend = self.make_backend()
        backend.execute_delay_s = 0.2
        first = sched.submit(self.make_request(backend, prompt='slow'), backend)
        self._wait_for_state(first, ES.RUNNING)
        second = sched.submit(self.make_request(backend, prompt='never-runs'),
                              backend)
        self.assertTrue(second.cancel())
        # Cancel takes effect immediately, without waiting for the worker.
        self.assertIs(second.state(), ES.CANCELLED)
        self.assertTrue(second.wait(0))
        self.assertTrue(first.wait(5))
        self.assertEqual(backend.execution_count, 1)
        m = sched.metrics()
        self.assertEqual(m.cancelled, 1)
        self.assertEqual(m.completed, 1)

    def test_cancel_of_running_work_is_cooperative(self):
        from .fakes import FakeBackend
        sched = self.make_scheduler()
        interruptible = FakeBackend(execute_delay_s=0.4,
                                    supports_cancellation=True)
        handle = sched.submit(self.make_request(interruptible, prompt='long'),
                              interruptible)
        self._wait_for_state(handle, ES.RUNNING)
        self.assertTrue(handle.cancel())
        self.assertTrue(handle.wait(5))
        self.assertIs(handle.state(), ES.CANCELLED)

        # A non-interruptible backend reports the truth: cannot cancel.
        stubborn = FakeBackend(execute_delay_s=0.2)
        handle2 = sched.submit(self.make_request(stubborn, prompt='stubborn'),
                               stubborn)
        self._wait_for_state(handle2, ES.RUNNING)
        self.assertFalse(handle2.cancel())
        self.assertTrue(handle2.wait(5))
        self.assertIs(handle2.state(), ES.COMPLETED)

    # -- bounded admission ---------------------------------------------------------

    def test_full_queue_raises_overload_at_submit(self):
        sched = self.make_capped_scheduler(queue_max=2, max_per_client=None)
        backend = self.make_backend()
        backend.execute_delay_s = 0.1
        handles = [sched.submit(self.make_request(backend, prompt='p0'), backend)]
        self._wait_for_state(handles[0], ES.RUNNING)
        handles.append(sched.submit(self.make_request(backend, prompt='p1'), backend))
        handles.append(sched.submit(self.make_request(backend, prompt='p2'), backend))
        # Queue now holds p1 and p2: full.
        with self.assertRaises(OverloadError) as ctx:
            sched.submit(self.make_request(backend, prompt='overflow'), backend)
        self.assertTrue(ctx.exception.retryable)
        m = sched.metrics()
        self.assertEqual(m.rejected, 1)
        self.assertEqual(m.submitted, 3)
        # Nothing was dropped silently: every admitted request ran.
        for h in handles:
            self.assertTrue(h.wait(5))
        self.assertEqual(backend.execution_count, 3)

    def test_per_client_cap_bounds_one_campaign(self):
        """The cap bounds one client's QUEUED backlog; other clients pass."""
        sched = self.make_capped_scheduler(queue_max=32, max_per_client=2)
        backend = self.make_backend()
        backend.execute_delay_s = 1.0
        running = sched.submit(
            self.make_request(backend, prompt='r',
                              metadata={'client': 'campaign'}), backend)
        self._wait_for_state(running, ES.RUNNING)
        queued = [sched.submit(
            self.make_request(backend, prompt=f'c{i}',
                              metadata={'client': 'campaign'}), backend)
            for i in range(2)]
        with self.assertRaises(OverloadError):
            sched.submit(self.make_request(backend, prompt='c3',
                                           metadata={'client': 'campaign'}),
                         backend)
        # A different client is not blocked by the campaign's backlog.
        sched.submit(self.make_request(backend, prompt='o1',
                                       metadata={'client': 'other'}), backend)
        cancelled = sched.shutdown(drain_timeout=0.0)
        self.assertEqual(cancelled, 3)  # c0, c1, o1 -- queued, never started

    # -- shutdown ------------------------------------------------------------------

    def test_shutdown_cancels_queued_and_lets_running_finish(self):
        sched = self.make_scheduler()
        backend = self.make_backend()
        backend.execute_delay_s = 0.1
        running = sched.submit(self.make_request(backend, prompt='running'),
                               backend)
        queued = sched.submit(self.make_request(backend, prompt='queued'),
                              backend)
        self._wait_for_state(running, ES.RUNNING)
        cancelled = sched.shutdown(drain_timeout=5.0)
        self.assertGreaterEqual(cancelled, 1)
        self.assertIs(queued.state(), ES.CANCELLED)
        self.assertTrue(running.wait(5), 'running work must be allowed to finish')
        self.assertIs(running.state(), ES.COMPLETED)
        with self.assertRaises(OverloadError):
            sched.submit(self.make_request(backend, prompt='after-shutdown'),
                         backend)

    # -- races ---------------------------------------------------------------------

    def test_concurrent_submit_cancel_never_double_counts(self):
        """Stress: many submits + cancels from many threads; afterwards the
        metrics must account for every submitted request exactly once."""
        sched = self.make_scheduler()
        backend = self.make_backend()
        backend.execute_delay_s = 0.005
        handles = []
        lock = threading.Lock()

        def worker(n):
            local = []
            for i in range(20):
                try:
                    h = sched.submit(
                        self.make_request(backend, prompt=f'{n}-{i}'), backend)
                except OverloadError:
                    continue  # bounded admission may refuse; that is correct
                local.append(h)
                if i % 3 == 0:
                    h.cancel()
            with lock:
                handles.extend(local)

        threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for h in handles:
            self.assertTrue(h.wait(10), 'a request never reached terminal')
        sched.shutdown(drain_timeout=5.0)
        m = sched.metrics()
        terminals = (m.completed + m.failed + m.cancelled + m.expired)
        self.assertEqual(terminals, m.submitted,
                         f'accounting mismatch: {m.snapshot()}')
        self.assertEqual(backend.execution_count
                         + m.cancelled + m.expired + m.active_now, m.submitted)


# ---------------------------------------------------------------------------
# Embedding backend conformance
# ---------------------------------------------------------------------------

class EmbeddingBackendConformanceMixin:
    """Contract tests for any :class:`~accelerator.contracts.embeddings.
    EmbeddingBackend` (the ensemble embedder migration).

    Subclasses implement ``make_backend()`` returning a FRESH backend.
    """

    def make_backend(self) -> EmbeddingBackend:
        raise NotImplementedError

    def make_valid_request(self, backend, texts=('hello',), **overrides
                            ) -> EmbeddingRequest:
        caps = backend.capabilities()
        base = dict(request_id='er-test', model=next(iter(caps.models)),
                    texts=texts)
        base.update(overrides)
        return EmbeddingRequest(**base)

    # -- shape truth -----------------------------------------------------------

    def test_vector_count_matches_texts_and_dimensions_declared(self):
        backend = self.make_backend()
        result = backend.embed(self.make_valid_request(backend,
                                                        ('a', 'b', 'c')))
        self.assertEqual(len(result.embeddings), 3)
        for vector in result.embeddings:
            self.assertEqual(len(vector), result.dimensions)
        self.assertEqual(result.dimensions,
                         backend.capabilities().dimensions)

    def test_request_id_round_trips(self):
        backend = self.make_backend()
        req = self.make_valid_request(backend)
        self.assertEqual(backend.embed(req).request_id, req.request_id)

    def test_model_reported_in_result(self):
        backend = self.make_backend()
        result = backend.embed(self.make_valid_request(backend))
        self.assertEqual(result.model,
                         next(iter(backend.capabilities().models)))

    # -- admission ---------------------------------------------------------------

    def test_unsupported_model_raises(self):
        backend = self.make_backend()
        with self.assertRaises(UnsupportedModelError):
            backend.embed(self.make_valid_request(backend,
                                                  model='no-such-model'))

    def test_empty_texts_refused_with_reason(self):
        backend = self.make_backend()
        with self.assertRaises(ExecutionError) as ctx:
            backend.supports(self.make_valid_request(backend, texts=()))
        self.assertEqual(ctx.exception.kind, ErrorKind.INVALID_REQUEST)

    def test_batch_over_limit_refused_at_admission(self):
        backend = self.make_backend()
        caps = backend.capabilities()
        if getattr(backend, '_max_texts', None) is None:
            self.skipTest('backend has no max_texts knob')
        backend._max_texts = 2
        try:
            with self.assertRaises(ExecutionError) as ctx:
                backend.supports(self.make_valid_request(backend,
                                                         ('a', 'b', 'c')))
            self.assertIn('max_texts', ctx.exception.message)
        finally:
            backend._max_texts = caps.max_texts

    def test_oversized_text_refused_at_admission(self):
        backend = self.make_backend()
        with self.assertRaises(ExecutionError) as ctx:
            backend.supports(self.make_valid_request(
                backend, ('x' * (backend.capabilities().max_text_chars
                                 + 1),)))
        self.assertIn('max_text_chars', ctx.exception.message)

    # -- no silent fallback + failure isolation ------------------------------------

    def test_no_silent_fallback_when_device_unavailable(self):
        backend = self.make_backend()
        if not hasattr(backend, 'device_ready'):
            self.skipTest('backend has no unavailability knob')
        backend.device_ready = False
        with self.assertRaises(ExecutionError) as ctx:
            backend.embed(self.make_valid_request(backend))
        self.assertEqual(ctx.exception.kind, ErrorKind.DEVICE_UNAVAILABLE)

    def test_failure_does_not_break_next_request(self):
        backend = self.make_backend()
        if not hasattr(backend, 'fail_on_text'):
            self.skipTest('backend has no failure-injection knob')
        backend.fail_on_text = 'BOOM'
        with self.assertRaises(ExecutionError) as ctx:
            backend.embed(self.make_valid_request(backend, ('BOOM',)))
        self.assertEqual(ctx.exception.kind, ErrorKind.BACKEND_FAILURE)
        ok = backend.embed(self.make_valid_request(backend, ('fine',)))
        self.assertEqual(len(ok.embeddings), 1)
