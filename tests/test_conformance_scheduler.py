#!/usr/bin/env python3
"""DirectScheduler and BoundedFifoScheduler runs of the shared scheduler
conformance suites (issue #27).

The suites live in :mod:`accelerator.testing`; both schedulers must pass
the same one -- that interchangeability is the contract.

Run:  python3 -m pytest tests/ -v
"""
from __future__ import annotations

import pathlib
import sys
import time
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from accelerator import ExecutionState as ES, InferenceRequest, \
    OverloadError, is_terminal
from accelerator.fakes import FakeBackend
from accelerator.schedulers import BoundedFifoScheduler, DirectScheduler
from accelerator.testing import (QueuedSchedulerConformanceMixin,
                                 SchedulerConformanceMixin)


def req(**overrides) -> InferenceRequest:
    base = dict(request_id='r', model='fake-model', prompt='hello',
                max_new_tokens=4)
    base.update(overrides)
    return InferenceRequest(**base)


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
        handles = [sched.submit(self.make_request(backend, prompt=f'p{i}'),
                                backend) for i in range(2)]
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

    def test_worker_threads_are_joinable_and_exit_after_shutdown(self):
        """Serving stacks drain by joining the scheduler's threads."""
        sched = BoundedFifoScheduler(queue_max=2, concurrency=1)
        threads = sched.threads
        self.assertEqual(len(threads), 1)
        self.assertTrue(threads[0].is_alive())
        sched.shutdown(drain_timeout=0.0)
        threads[0].join(timeout=5.0)
        self.assertFalse(threads[0].is_alive())
        # A fresh list each call, but the same thread objects.
        self.assertIs(sched.threads[0], threads[0])


if __name__ == '__main__':
    unittest.main(verbosity=2)
