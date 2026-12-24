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
from accelerator.schedulers import DirectScheduler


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
