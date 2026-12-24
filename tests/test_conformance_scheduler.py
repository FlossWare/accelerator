#!/usr/bin/env python3
"""Scheduler contract conformance suite (issues #26, #27).

Any :class:`~accelerator.contracts.ExecutionScheduler` must pass every test
here: subclass :class:`SchedulerConformanceMixin` and implement
``make_scheduler()``.  :class:`DirectScheduler` is the reference
implementation; the bounded FIFO scheduler (issue #27) must pass the same
suite -- that is what makes the two interchangeable.

Run:  python3 -m pytest tests/ -v
"""
from __future__ import annotations

import pathlib
import sys
import threading
import time
import unittest
import uuid

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from accelerator import (ErrorKind, ExecutionError, ExecutionEvent,
                         ExecutionHandle, ExecutionScheduler, ExecutionState,
                         ExecutionState as ES, InferenceRequest,
                         OverloadError, UnsupportedModelError,
                         is_terminal)
from accelerator.contracts.observer import ExecutionObserver
from accelerator.fakes import FakeBackend, FakeModelRegistry
from accelerator.schedulers import BoundedFifoScheduler, DirectScheduler


def req(model: str = 'fake-model', prompt: str = 'hello',
        max_new_tokens: int = 4, **overrides) -> InferenceRequest:
    base = dict(request_id=f'req-{uuid.uuid4().hex[:8]}',
                model=model, prompt=prompt, max_new_tokens=max_new_tokens)
    base.update(overrides)
    return InferenceRequest(**base)


class RecordingObserver(ExecutionObserver):
    def __init__(self):
        self.events: list[ExecutionEvent] = []
        self._lock = threading.Lock()

    def on_event(self, event: ExecutionEvent) -> None:
        with self._lock:
            self.events.append(event)

    def transitions(self):
        return [(e.from_state, e.to_state) for e in self.events]


class SchedulerConformanceMixin:
    """Contract tests parameterized by ``make_scheduler()``.

    Subclasses implement ``make_scheduler()`` returning a FRESH scheduler.
    ``submit_and_wait()`` submits and waits, returning the handle -- async (FIFO)
    and inline (direct) implementations behave identically to callers.
    """

    def make_scheduler(self, observers=None) -> ExecutionScheduler:
        raise NotImplementedError

    def make_backend(self) -> FakeBackend:
        return FakeBackend()

    def submit_and_wait(self, sched, backend, request, timeout=10.0):
        handle = sched.submit(request, backend)
        self.assertIsInstance(handle, ExecutionHandle)
        self.assertTrue(handle.wait(timeout), 'request never reached terminal')
        return handle

    # -- happy path ------------------------------------------------------------

    def test_completed_request_reports_truthful_result(self):
        sched = self.make_scheduler()
        backend = self.make_backend()
        handle = self.submit_and_wait(sched, backend, req(prompt='hello'))
        self.assertIs(handle.state(), ES.COMPLETED)
        result = handle.result()
        self.assertEqual(result.backend, backend.name)
        self.assertEqual(result.device, next(iter(backend.capabilities().devices)))
        self.assertEqual(result.request_id, handle.request_id)
        self.assertGreaterEqual(result.generated_tokens, 1)

    def test_state_never_moves_after_terminal(self):
        sched = self.make_scheduler()
        handle = self.submit_and_wait(sched, self.make_backend(), req())
        terminal = handle.state()
        self.assertTrue(is_terminal(terminal))
        time.sleep(0.01)
        self.assertEqual(handle.state(), terminal)

    def test_wait_returns_true_for_terminal_handle(self):
        sched = self.make_scheduler()
        handle = self.submit_and_wait(sched, self.make_backend(), req())
        self.assertTrue(handle.wait(0))

    # -- admission ----------------------------------------------------------------

    def test_unsupported_model_rejected_at_submit(self):
        sched = self.make_scheduler()
        with self.assertRaises(UnsupportedModelError):
            sched.submit(req(model='no-such-model'), self.make_backend())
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
        class PickyBackend(FakeBackend):
            def supports(self, request):
                if request.prompt == 'way too long':
                    raise ExecutionError(
                        ErrorKind.INVALID_REQUEST,
                        'prompt exceeds the NPUW KV window (64+64)')
                return super().supports(request)

        sched = self.make_scheduler()
        with self.assertRaises(ExecutionError) as ctx:
            sched.submit(req(prompt='way too long'), PickyBackend())
        self.assertIn('KV window', str(ctx.exception))
        self.assertEqual(sched.metrics().rejected, 1)

    # -- failure propagation ---------------------------------------------------------

    def test_backend_failure_surfaces_as_failed_state(self):
        sched = self.make_scheduler()
        backend = self.make_backend()
        backend.fail_on_prompt = 'BOOM'
        handle = self.submit_and_wait(sched, backend, req(prompt='BOOM'))
        self.assertIs(handle.state(), ES.FAILED)
        with self.assertRaises(ExecutionError) as ctx:
            handle.result()
        self.assertEqual(ctx.exception.kind, ErrorKind.BACKEND_FAILURE)
        m = sched.metrics()
        self.assertEqual(m.failed, 1)
        # The next request through the same scheduler still works.
        handle2 = self.submit_and_wait(sched, backend, req(prompt='fine'))
        self.assertIs(handle2.state(), ES.COMPLETED)

    # -- metrics ------------------------------------------------------------------

    def test_metrics_distinguish_outcomes(self):
        sched = self.make_scheduler()
        backend = self.make_backend()
        backend.fail_on_prompt = 'BOOM'
        self.submit_and_wait(sched, backend, req(prompt='ok'))
        self.submit_and_wait(sched, backend, req(prompt='BOOM'))
        m = sched.metrics()
        self.assertEqual(m.submitted, 2)
        self.assertEqual(m.completed, 1)
        self.assertEqual(m.failed, 1)
        self.assertEqual(m.queued_now, 0)
        self.assertEqual(m.active_now, 0)

    def test_metrics_snapshot_is_a_copy(self):
        sched = self.make_scheduler()
        self.submit_and_wait(sched, self.make_backend(), req())
        snap = sched.metrics()
        snap.completed = 999
        self.assertEqual(sched.metrics().completed, 1)

    # -- observers ----------------------------------------------------------------

    def test_observer_receives_terminal_transition(self):
        obs = RecordingObserver()
        sched = self.make_scheduler(observers=[obs])
        self.submit_and_wait(sched, self.make_backend(), req())
        terminals = [t for (_, t) in obs.transitions()]
        self.assertIn(ES.COMPLETED, terminals)

    def test_observer_exception_does_not_break_execution(self):
        class BadObserver(ExecutionObserver):
            def on_event(self, event):
                raise RuntimeError('observer bug')

        sched = self.make_scheduler(observers=[BadObserver()])
        handle = self.submit_and_wait(sched, self.make_backend(), req())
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
        first = sched.submit(req(prompt='slow'), backend)
        self._wait_for_state(first, ES.RUNNING)
        # Deadline is in the past by the time the worker gets to it.
        second = sched.submit(req(prompt='dead',
                                  deadline=time.monotonic() + 0.05),
                              backend)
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
        first = sched.submit(req(prompt='slow'), backend)
        self._wait_for_state(first, ES.RUNNING)
        second = sched.submit(req(prompt='queued-behind-slow',
                                  deadline=time.monotonic() + 0.1),
                              backend)
        self.assertTrue(second.wait(5))
        self.assertIs(second.state(), ES.EXPIRED)
        self.assertTrue(first.wait(5))
        self.assertEqual(backend.execution_count, 1)

    # -- cancellation -----------------------------------------------------------

    def test_cancelled_queued_jobs_are_never_dispatched(self):
        sched = self.make_scheduler()
        backend = self.make_backend()
        backend.execute_delay_s = 0.2
        first = sched.submit(req(prompt='slow'), backend)
        self._wait_for_state(first, ES.RUNNING)
        second = sched.submit(req(prompt='never-runs'), backend)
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
        sched = self.make_scheduler()
        interruptible = FakeBackend(execute_delay_s=0.4,
                                    supports_cancellation=True)
        handle = sched.submit(req(prompt='long'), interruptible)
        self._wait_for_state(handle, ES.RUNNING)
        self.assertTrue(handle.cancel())
        self.assertTrue(handle.wait(5))
        self.assertIs(handle.state(), ES.CANCELLED)

        # A non-interruptible backend reports the truth: cannot cancel.
        stubborn = FakeBackend(execute_delay_s=0.2)
        handle2 = sched.submit(req(prompt='stubborn'), stubborn)
        self._wait_for_state(handle2, ES.RUNNING)
        self.assertFalse(handle2.cancel())
        self.assertTrue(handle2.wait(5))
        self.assertIs(handle2.state(), ES.COMPLETED)

    # -- bounded admission ---------------------------------------------------------

    def test_full_queue_raises_overload_at_submit(self):
        sched = self.make_capped_scheduler(queue_max=2, max_per_client=None)
        backend = self.make_backend()
        backend.execute_delay_s = 0.1
        handles = [sched.submit(req(prompt='p0'), backend)]
        self._wait_for_state(handles[0], ES.RUNNING)
        handles.append(sched.submit(req(prompt='p1'), backend))
        handles.append(sched.submit(req(prompt='p2'), backend))
        # Queue now holds p1 and p2: full.
        with self.assertRaises(OverloadError) as ctx:
            sched.submit(req(prompt='overflow'), backend)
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
        running = sched.submit(req(prompt='r',
                                   metadata={'client': 'campaign'}), backend)
        self._wait_for_state(running, ES.RUNNING)
        queued = [sched.submit(req(prompt=f'c{i}',
                                   metadata={'client': 'campaign'}), backend)
                  for i in range(2)]
        with self.assertRaises(OverloadError):
            sched.submit(req(prompt='c3', metadata={'client': 'campaign'}),
                         backend)
        # A different client is not blocked by the campaign's backlog.
        other = sched.submit(req(prompt='o1', metadata={'client': 'other'}),
                             backend)
        cancelled = sched.shutdown(drain_timeout=0.0)
        self.assertEqual(cancelled, 3)  # c0, c1, o1 -- queued, never started

    # -- shutdown ------------------------------------------------------------------

    def test_shutdown_cancels_queued_and_lets_running_finish(self):
        sched = self.make_scheduler()
        backend = self.make_backend()
        backend.execute_delay_s = 0.1
        running = sched.submit(req(prompt='running'), backend)
        queued = sched.submit(req(prompt='queued'), backend)
        self._wait_for_state(running, ES.RUNNING)
        cancelled = sched.shutdown(drain_timeout=5.0)
        self.assertGreaterEqual(cancelled, 1)
        self.assertIs(queued.state(), ES.CANCELLED)
        self.assertTrue(running.wait(5), 'running work must be allowed to finish')
        self.assertIs(running.state(), ES.COMPLETED)
        with self.assertRaises(OverloadError):
            sched.submit(req(prompt='after-shutdown'), backend)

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
                    h = sched.submit(req(prompt=f'{n}-{i}'), backend)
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


class BoundedFifoSchedulerConformance(QueuedSchedulerConformanceMixin,
                                      unittest.TestCase):
    """The bounded FIFO scheduler against the full suite."""

    def make_scheduler(self, observers=None) -> BoundedFifoScheduler:
        # Small bounds so the admission tests exercise the caps.
        return BoundedFifoScheduler(queue_max=4, concurrency=1,
                                    max_per_client=8, observers=observers)

    def make_capped_scheduler(self, queue_max: int,
                              max_per_client: int | None
                              ) -> BoundedFifoScheduler:
        return BoundedFifoScheduler(queue_max=queue_max, concurrency=1,
                                    max_per_client=max_per_client)

    def test_concurrency_above_one_executes_in_parallel(self):
        sched = BoundedFifoScheduler(queue_max=8, concurrency=2)
        backend = self.make_backend()
        backend.execute_delay_s = 0.2
        t0 = time.monotonic()
        handles = [sched.submit(req(prompt=f'p{i}'), backend) for i in range(2)]
        for h in handles:
            self.assertTrue(h.wait(10))
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 0.38,
                        'two requests should overlap on two workers')

    def test_queue_max_and_concurrency_are_validated(self):
        with self.assertRaises(ValueError):
            BoundedFifoScheduler(queue_max=0)
        with self.assertRaises(ValueError):
            BoundedFifoScheduler(concurrency=0)
        with self.assertRaises(ValueError):
            BoundedFifoScheduler(max_per_client=0)


class DirectSchedulerConformance(SchedulerConformanceMixin, unittest.TestCase):
    """The reference run: the direct scheduler."""

    def make_scheduler(self, observers=None) -> DirectScheduler:
        return DirectScheduler(observers=observers)

    def test_direct_submit_is_synchronous(self):
        """Direct scheduler executes inline: submit returns a terminal handle."""
        sched = DirectScheduler()
        handle = sched.submit(req(), self.make_backend())
        self.assertTrue(is_terminal(handle.state()))
        self.assertTrue(handle.wait(0))

    def test_direct_cancel_is_truthfully_false(self):
        """Work already ran; cancel must say so rather than pretend."""
        sched = DirectScheduler()
        handle = sched.submit(req(), self.make_backend())
        self.assertFalse(handle.cancel())

    def test_direct_after_shutdown_refuses_submission(self):
        sched = DirectScheduler()
        sched.shutdown()
        with self.assertRaises(OverloadError):
            sched.submit(req(), self.make_backend())


if __name__ == '__main__':
    unittest.main(verbosity=2)
